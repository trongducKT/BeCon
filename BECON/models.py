from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


EPS = 1e-6


def build_mlp(
    input_dim: int,
    hidden_dims: Iterable[int],
    output_dim: int,
    activation: type[nn.Module] = nn.ReLU,
    output_activation: nn.Module | None = None,
) -> nn.Sequential:
    dims = [input_dim, *hidden_dims, output_dim]
    layers = []
    for idx in range(len(dims) - 1):
        layers.append(nn.Linear(dims[idx], dims[idx + 1]))
        if idx < len(dims) - 2:
            layers.append(activation())
    if output_activation is not None:
        layers.append(output_activation)
    return nn.Sequential(*layers)


class SharedLatentEncoder(nn.Module):
    def __init__(self, state_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, latent_dim),
        )
        self.layer_norm = nn.LayerNorm(latent_dim)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.layer_norm(self.encoder(states))


class LatentDynamics(nn.Module):
    def __init__(self, latent_dim: int, action_dim: int) -> None:
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim + action_dim, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, latent_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(latent_dim + action_dim, 256),
            nn.ELU(),
            nn.Linear(256, latent_dim),
            nn.Sigmoid(),
        )
        self.layer_norm = nn.LayerNorm(latent_dim)

    def forward(self, latents: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat([latents, actions], dim=-1)
        delta = self.model(inputs)
        residual_gate = self.gate(inputs)
        return self.layer_norm(latents + residual_gate * delta)


class TemporalProjector(nn.Module):
    def __init__(self, latent_dim: int, projector_dim: int) -> None:
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ELU(),
            nn.Linear(latent_dim, projector_dim),
        )

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.projector(latents), dim=-1)


@dataclass
class BeliefState:
    sample: torch.Tensor
    mean: torch.Tensor
    logvar: torch.Tensor
    std: torch.Tensor
    uncertainty: torch.Tensor
    # P1: per-objective uncertainty [batch, reward_dim]; None when reward_dim==1
    uncertainty_per_obj: torch.Tensor | None = None


class FlattenMLPEncoder(nn.Module):
    def __init__(self, input_dim: int, belief_dim: int, max_history_length: int) -> None:
        super().__init__()
        self.max_history_length = max_history_length
        hidden_dim = max(256, belief_dim * 4)
        self.model = nn.Sequential(
            nn.Linear(input_dim * max_history_length, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, belief_dim),
        )

    def forward(self, sequences: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = sequences.shape
        steps = torch.arange(seq_len, device=sequences.device).unsqueeze(0)
        mask = (steps < lengths.unsqueeze(1)).to(sequences.dtype).unsqueeze(-1)
        masked = sequences * mask
        return self.model(masked.reshape(batch_size, -1))


class TemporalConvEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        belief_dim: int,
        kernel_size: int = 3,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        padding = max(kernel_size // 2, 0)
        self.input_proj = nn.Conv1d(input_dim, belief_dim, kernel_size=1)
        layers: list[nn.Module] = []
        for _ in range(max(num_layers, 1)):
            layers.extend(
                [
                    nn.Conv1d(belief_dim, belief_dim, kernel_size=kernel_size, padding=padding),
                    nn.ELU(),
                ]
            )
        self.temporal = nn.Sequential(*layers)
        self.output_norm = nn.LayerNorm(belief_dim)

    def forward(self, sequences: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = sequences.shape
        steps = torch.arange(seq_len, device=sequences.device).unsqueeze(0)
        mask = (steps < lengths.unsqueeze(1)).to(sequences.dtype).unsqueeze(-1)
        masked = sequences * mask
        x = masked.transpose(1, 2)
        x = self.input_proj(x)
        residual = x
        x = self.temporal(x) + residual
        x = x.transpose(1, 2)
        gather_idx = (lengths - 1).clamp(min=0, max=seq_len - 1)
        batch_idx = torch.arange(batch_size, device=sequences.device)
        gathered = x[batch_idx, gather_idx]
        return self.output_norm(gathered)


class TransformerBeliefEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        belief_dim: int,
        max_history_length: int,
        num_heads: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        if belief_dim % max(num_heads, 1) != 0:
            raise ValueError(
                f"belief_dim={belief_dim} must be divisible by num_heads={num_heads} for the transformer encoder."
            )
        self.max_history_length = max_history_length
        self.input_proj = nn.Linear(input_dim, belief_dim)
        self.position_embed = nn.Parameter(torch.zeros(max_history_length, belief_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=belief_dim,
            nhead=num_heads,
            dim_feedforward=max(4 * belief_dim, 256),
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=max(num_layers, 1))
        self.output_norm = nn.LayerNorm(belief_dim)

    def forward(self, sequences: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = sequences.shape
        safe_lengths = lengths.clamp(min=1, max=seq_len)
        x = self.input_proj(sequences) + self.position_embed[:seq_len].unsqueeze(0)
        steps = torch.arange(seq_len, device=sequences.device).unsqueeze(0)
        key_padding_mask = steps >= safe_lengths.unsqueeze(1)
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        gather_idx = (safe_lengths - 1).clamp(min=0, max=seq_len - 1)
        batch_idx = torch.arange(batch_size, device=sequences.device)
        gathered = x[batch_idx, gather_idx]
        return self.output_norm(gathered)


class BeliefContextEncoder(nn.Module):
    """Configurable history-conditioned belief encoder.

    Supports GRU, flatten-MLP, TCN, and Transformer backbones over the same
    history window.  When reward_dim > 1, K separate uncertainty heads are
    added so the model can gate preference fusion per objective.
    """

    def __init__(
        self,
        input_dim: int,
        belief_dim: int,
        reward_dim: int = 1,
        encoder_type: str = "gru",
        max_history_length: int = 8,
        transformer_heads: int = 4,
        transformer_layers: int = 2,
        tcn_layers: int = 2,
        tcn_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.reward_dim = reward_dim
        self.encoder_type = encoder_type
        self.max_history_length = max_history_length
        if encoder_type == "gru":
            self.sequence_encoder = nn.GRU(input_dim, belief_dim, batch_first=True)
        elif encoder_type == "mlp":
            self.sequence_encoder = FlattenMLPEncoder(input_dim, belief_dim, max_history_length=max_history_length)
        elif encoder_type == "tcn":
            self.sequence_encoder = TemporalConvEncoder(
                input_dim=input_dim,
                belief_dim=belief_dim,
                kernel_size=tcn_kernel_size,
                num_layers=tcn_layers,
            )
        elif encoder_type == "transformer":
            self.sequence_encoder = TransformerBeliefEncoder(
                input_dim=input_dim,
                belief_dim=belief_dim,
                max_history_length=max_history_length,
                num_heads=transformer_heads,
                num_layers=transformer_layers,
            )
        else:  # pragma: no cover - validated at CLI/config level
            raise ValueError(f"Unsupported belief encoder type: {encoder_type!r}")
        self.post = nn.Sequential(
            nn.Linear(belief_dim, belief_dim),
            nn.ELU(),
            nn.Linear(belief_dim, belief_dim),
            nn.ELU(),
        )
        self.mean_head = nn.Linear(belief_dim, belief_dim)
        self.logvar_head = nn.Linear(belief_dim, belief_dim)
        self.layer_norm = nn.LayerNorm(belief_dim)

        # P1: one scalar logvar head per objective
        if reward_dim > 1:
            self.obj_logvar_heads = nn.ModuleList(
                [nn.Linear(belief_dim, 1) for _ in range(reward_dim)]
            )
        else:
            self.obj_logvar_heads = None

    def forward(
        self,
        sequences: torch.Tensor,
        lengths: torch.Tensor,
        sample: bool | None = None,
    ) -> BeliefState:
        if sample is None:
            sample = self.training
        flat_lengths = lengths.view(-1).long().clamp(min=0, max=sequences.shape[1])
        zero_mask = flat_lengths.eq(0).unsqueeze(-1)
        if self.encoder_type == "gru":
            outputs, _ = self.sequence_encoder(sequences)
            gather_idx = (flat_lengths - 1).clamp(min=0)
            batch_idx = torch.arange(sequences.shape[0], device=sequences.device)
            gathered = outputs[batch_idx, gather_idx]
        else:
            gathered = self.sequence_encoder(sequences, flat_lengths)
        gathered = torch.where(zero_mask, torch.zeros_like(gathered), gathered)

        hidden = self.layer_norm(self.post(gathered))
        mean = self.mean_head(hidden)
        logvar = torch.clamp(self.logvar_head(hidden), min=-6.0, max=2.0)
        std = torch.exp(0.5 * logvar)

        if sample:
            sampled = mean + torch.randn_like(mean) * std
        else:
            sampled = mean

        mean = torch.where(zero_mask, torch.zeros_like(mean), mean)
        logvar = torch.where(zero_mask, torch.zeros_like(logvar), logvar)
        std = torch.where(zero_mask, torch.zeros_like(std), std)
        sampled = torch.where(zero_mask, torch.zeros_like(sampled), sampled)
        # Scalar aggregate uncertainty (backward-compatible)
        uncertainty = std.mean(dim=-1, keepdim=True)

        # P1: per-objective scalar uncertainties [batch, reward_dim]
        uncertainty_per_obj: torch.Tensor | None = None
        if self.obj_logvar_heads is not None:
            per_obj_logvars = torch.cat(
                [head(hidden).clamp(-6.0, 2.0) for head in self.obj_logvar_heads],
                dim=-1,
            )  # [batch, reward_dim]
            per_obj_stds = torch.exp(0.5 * per_obj_logvars)
            per_obj_stds = torch.where(
                zero_mask, torch.zeros_like(per_obj_stds), per_obj_stds
            )
            uncertainty_per_obj = per_obj_stds  # [batch, reward_dim]

        return BeliefState(
            sample=sampled,
            mean=mean,
            logvar=logvar,
            std=std,
            uncertainty=uncertainty,
            uncertainty_per_obj=uncertainty_per_obj,
        )


@dataclass
class PolicyOutput:
    actions: torch.Tensor
    log_probs: torch.Tensor
    mean_actions: torch.Tensor


class BeliefConditionedConstrainedModel(nn.Module):
    """Belief-conditioned constrained MORL model.

    Improvements over baseline:
      P1 – factored per-objective belief uncertainty (via BeliefContextEncoder)
      P3 – distributional constraint head with CVaR penalty
    """

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 2.0

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        reward_dim: int,
        latent_dim: int = 64,
        budget_dim: int = 1,
        history_feature_dim: int = 1,
        intent_dim: int = 64,
        history_length: int = 8,
        belief_encoder_type: str = "gru",
        belief_transformer_heads: int = 4,
        belief_transformer_layers: int = 2,
        belief_tcn_layers: int = 2,
        belief_tcn_kernel_size: int = 3,
        actor_hidden_dims: Tuple[int, ...] = (256, 256),
        critic_hidden_dims: Tuple[int, ...] = (256, 256),
        num_atoms: int = 51,
        value_min: float = -500.0,
        value_max: float = 500.0,
        projector_dim: int = 64,
        # P3: distributional constraint
        num_cost_atoms: int = 51,
        cost_max: float = 1.0,
        cvar_alpha: float = 0.9,
        dual_mode: str = "context",
        fixed_dual_penalty: float = 1.0,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.reward_dim = reward_dim
        self.latent_dim = latent_dim
        self.budget_dim = budget_dim
        self.history_feature_dim = history_feature_dim
        self.intent_dim = intent_dim
        self.history_length = history_length
        effective_history_length = max(history_length, 1)
        self.belief_encoder_type = belief_encoder_type
        self.num_atoms = num_atoms
        self.value_min = float(value_min)
        self.value_max = float(value_max)
        self.num_cost_atoms = num_cost_atoms
        self.cost_max = float(cost_max)
        self.cvar_alpha = float(cvar_alpha)
        self.dual_mode = str(dual_mode)
        self.fixed_dual_penalty = float(fixed_dual_penalty)
        valid_dual_modes = {"context", "global", "budget", "belief", "fixed"}
        if self.dual_mode not in valid_dual_modes:
            raise ValueError(f"Unknown dual_mode={self.dual_mode!r}; expected one of {sorted(valid_dual_modes)}")

        self.encoder = SharedLatentEncoder(state_dim, latent_dim)
        self.dynamics = LatentDynamics(latent_dim, action_dim)
        self.temporal_projector = TemporalProjector(latent_dim, projector_dim)
        # P1: pass reward_dim so encoder builds per-objective logvar heads
        self.context_encoder = BeliefContextEncoder(
            history_feature_dim,
            intent_dim,
            reward_dim=reward_dim,
            encoder_type=belief_encoder_type,
            max_history_length=effective_history_length,
            transformer_heads=belief_transformer_heads,
            transformer_layers=belief_transformer_layers,
            tcn_layers=belief_tcn_layers,
            tcn_kernel_size=belief_tcn_kernel_size,
        )

        actor_input_dim = latent_dim + reward_dim + budget_dim + intent_dim
        critic_input_dim = latent_dim + action_dim + reward_dim + budget_dim + intent_dim
        constraint_input_dim = latent_dim + action_dim + reward_dim + budget_dim + intent_dim
        if self.dual_mode == "context":
            lagrange_input_dim = budget_dim + intent_dim
        elif self.dual_mode == "budget":
            lagrange_input_dim = budget_dim
        elif self.dual_mode == "belief":
            lagrange_input_dim = intent_dim
        else:
            lagrange_input_dim = 0
        probe_input_dim = latent_dim + action_dim + reward_dim + budget_dim + intent_dim + 1

        self.policy_head = build_mlp(actor_input_dim, actor_hidden_dims, action_dim * 2, activation=nn.ELU)
        self.q1_head = build_mlp(critic_input_dim, critic_hidden_dims, reward_dim * num_atoms, activation=nn.ELU)
        self.q2_head = build_mlp(critic_input_dim, critic_hidden_dims, reward_dim * num_atoms, activation=nn.ELU)
        # P3: distributional constraint head outputs num_cost_atoms logits
        self.constraint_head = build_mlp(constraint_input_dim, critic_hidden_dims, num_cost_atoms, activation=nn.ELU)
        self.lagrange_head = (
            build_mlp(lagrange_input_dim, critic_hidden_dims, 1, activation=nn.ELU)
            if lagrange_input_dim > 0
            else None
        )
        if self.dual_mode == "global":
            self.global_lagrange_logit = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("global_lagrange_logit", None)
        self.context_preference_head = build_mlp(intent_dim, critic_hidden_dims, reward_dim, activation=nn.ELU)
        self.context_budget_head = build_mlp(intent_dim, critic_hidden_dims, 1, activation=nn.ELU)
        self.context_transition = build_mlp(intent_dim + history_feature_dim, critic_hidden_dims, intent_dim, activation=nn.ELU)
        self.probe_head = build_mlp(probe_input_dim, critic_hidden_dims, 1, activation=nn.ELU)

        # Backward-compatible aliases
        self.intent_encoder = self.context_encoder
        self.preference_head = self.context_preference_head
        self.budget_head = self.context_budget_head
        self.intent_transition = self.context_transition

        if self.lagrange_head is not None:
            for module in self.lagrange_head.modules():
                if isinstance(module, nn.Linear):
                    nn.init.zeros_(module.bias)

        # Q-value support
        support = torch.linspace(self.value_min, self.value_max, self.num_atoms)
        self.register_buffer("support", support)

        # P3: cost distribution support [0, cost_max]
        cost_support = torch.linspace(0.0, self.cost_max, self.num_cost_atoms)
        self.register_buffer("cost_support", cost_support)

    def set_value_support(self, value_min: float, value_max: float) -> None:
        self.value_min = float(value_min)
        self.value_max = float(value_max)
        support = torch.linspace(
            self.value_min,
            self.value_max,
            self.num_atoms,
            device=self.support.device,
            dtype=self.support.dtype,
        )
        self.support.copy_(support)

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        return self.encoder(states)

    def zero_intent(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros((batch_size, self.intent_dim), device=device, dtype=dtype)

    def infer_belief(
        self,
        histories: torch.Tensor,
        history_lengths: torch.Tensor,
        sample: bool | None = None,
    ) -> BeliefState:
        return self.context_encoder(histories, history_lengths, sample=sample)

    def infer_intent(self, histories: torch.Tensor, history_lengths: torch.Tensor) -> torch.Tensor:
        return self.infer_belief(histories, history_lengths).sample

    def decode_belief(
        self,
        beliefs: torch.Tensor,
        objective_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inferred_preferences = F.softplus(self.context_preference_head(beliefs)) * objective_masks + objective_masks * EPS
        inferred_preferences = inferred_preferences / torch.clamp(inferred_preferences.sum(dim=-1, keepdim=True), min=EPS)
        inferred_budgets = F.softplus(self.context_budget_head(beliefs))
        return inferred_preferences, inferred_budgets

    def infer_preference_budget(
        self,
        histories: torch.Tensor,
        history_lengths: torch.Tensor,
        objective_masks: torch.Tensor,
        sample: bool | None = None,
    ) -> tuple[BeliefState, torch.Tensor, torch.Tensor]:
        belief_state = self.infer_belief(histories, history_lengths, sample=sample)
        inferred_preferences, inferred_budgets = self.decode_belief(belief_state.sample, objective_masks)
        return belief_state, inferred_preferences, inferred_budgets

    def predict_next_intent(self, intents: torch.Tensor, transition_features: torch.Tensor) -> torch.Tensor:
        return self.context_transition(torch.cat([intents, transition_features], dim=-1))

    def predict_next_latent(self, latents: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.dynamics(latents, actions)

    def project_latent(self, latents: torch.Tensor) -> torch.Tensor:
        return self.temporal_projector(latents)

    def probe_value(
        self,
        latents: torch.Tensor,
        actions: torch.Tensor,
        preferences: torch.Tensor,
        budgets: torch.Tensor,
        intents: torch.Tensor | None = None,
        uncertainties: torch.Tensor | None = None,
    ) -> torch.Tensor:
        intents = self.zero_intent(latents.shape[0], latents.device, latents.dtype) if intents is None else intents
        if uncertainties is None:
            uncertainties = torch.zeros((latents.shape[0], 1), device=latents.device, dtype=latents.dtype)
        inputs = torch.cat([latents, actions, preferences, budgets, intents, uncertainties], dim=-1)
        return F.softplus(self.probe_head(inputs))

    def _reshape_logits(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.view(logits.shape[0], self.reward_dim, self.num_atoms)

    def q_expectation_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        return torch.sum(probs * self.support.view(1, 1, -1), dim=-1)

    def critic_distribution(
        self,
        latents: torch.Tensor,
        actions: torch.Tensor,
        preferences: torch.Tensor,
        budgets: torch.Tensor,
        intents: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        intents = self.zero_intent(latents.shape[0], latents.device, latents.dtype) if intents is None else intents
        inputs = torch.cat([latents, actions, preferences, budgets, intents], dim=-1)
        logits1 = self._reshape_logits(self.q1_head(inputs))
        logits2 = self._reshape_logits(self.q2_head(inputs))
        return logits1, logits2

    def critic(
        self,
        latents: torch.Tensor,
        actions: torch.Tensor,
        preferences: torch.Tensor,
        budgets: torch.Tensor,
        intents: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits1, logits2 = self.critic_distribution(latents, actions, preferences, budgets, intents=intents)
        return self.q_expectation_from_logits(logits1), self.q_expectation_from_logits(logits2)

    def _policy_stats(
        self,
        latents: torch.Tensor,
        preferences: torch.Tensor,
        budgets: torch.Tensor,
        intents: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        intents = self.zero_intent(latents.shape[0], latents.device, latents.dtype) if intents is None else intents
        stats = self.policy_head(torch.cat([latents, preferences, budgets, intents], dim=-1))
        means, log_stds = torch.chunk(stats, 2, dim=-1)
        log_stds = torch.clamp(log_stds, min=self.LOG_STD_MIN, max=self.LOG_STD_MAX)
        return means, log_stds

    def sample_action(
        self,
        latents: torch.Tensor,
        preferences: torch.Tensor,
        budgets: torch.Tensor,
        action_masks: torch.Tensor,
        intents: torch.Tensor | None = None,
    ) -> PolicyOutput:
        means, log_stds = self._policy_stats(latents, preferences, budgets, intents=intents)
        stds = log_stds.exp()
        normals = Normal(means, stds)
        raw_actions = normals.rsample()
        squashed_actions = torch.tanh(raw_actions)
        safe_actions = squashed_actions * action_masks
        correction = torch.log(1 - squashed_actions.pow(2) + EPS)
        log_probs = (normals.log_prob(raw_actions) - correction) * action_masks
        log_probs = log_probs.sum(dim=-1, keepdim=True)
        mean_actions = torch.tanh(means) * action_masks
        return PolicyOutput(
            actions=safe_actions,
            log_probs=log_probs,
            mean_actions=mean_actions,
        )

    def blend_preferences(
        self,
        preferences: torch.Tensor,
        objective_masks: torch.Tensor,
        budgets: torch.Tensor,
        intents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del budgets, intents
        base = preferences * objective_masks
        base = base + objective_masks * EPS
        return base / torch.clamp(base.sum(dim=-1, keepdim=True), min=EPS)

    # ------------------------------------------------------------------
    # P3: Distributional constraint with CVaR
    # ------------------------------------------------------------------

    def constraint_distribution(
        self,
        latents: torch.Tensor,
        actions: torch.Tensor,
        preferences: torch.Tensor,
        budgets: torch.Tensor,
        intents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns raw logits [batch, num_cost_atoms] over the cost support."""
        intents = self.zero_intent(latents.shape[0], latents.device, latents.dtype) if intents is None else intents
        inputs = torch.cat([latents, actions, preferences, budgets, intents], dim=-1)
        return self.constraint_head(inputs)  # [batch, num_cost_atoms]

    def cvar_constraint(
        self,
        logits: torch.Tensor,
        alpha: float | None = None,
    ) -> torch.Tensor:
        """Conditional Value-at-Risk of the cost distribution.

        CVaR_α = E[cost | cost ≥ VaR_α].  Returns [batch, 1].

        When alpha=1.0 this reduces to the maximum; when alpha=0.0 it is the
        mean.  Default alpha is self.cvar_alpha (typically 0.9 for conservative
        safety without being overly pessimistic).
        """
        if alpha is None:
            alpha = self.cvar_alpha
        probs = F.softmax(logits, dim=-1)                        # [batch, N]
        cdf = probs.cumsum(dim=-1)                               # [batch, N]
        # Tail mask: atoms at or above the α-quantile
        tail_mask = (cdf >= alpha).float()
        tail_probs = probs * tail_mask
        tail_sum = tail_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        tail_probs = tail_probs / tail_sum
        return (tail_probs * self.cost_support.unsqueeze(0)).sum(dim=-1, keepdim=True)

    def expected_constraint_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Expected cost under the learned cost distribution [batch, 1]."""
        probs = F.softmax(logits, dim=-1)
        return (probs * self.cost_support.unsqueeze(0)).sum(dim=-1, keepdim=True)

    def expected_constraint(
        self,
        latents: torch.Tensor,
        actions: torch.Tensor,
        preferences: torch.Tensor,
        budgets: torch.Tensor,
        intents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns mean cost estimate [batch, 1]."""
        logits = self.constraint_distribution(latents, actions, preferences, budgets, intents=intents)
        return self.expected_constraint_from_logits(logits)

    def constraint(
        self,
        latents: torch.Tensor,
        actions: torch.Tensor,
        preferences: torch.Tensor,
        budgets: torch.Tensor,
        intents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns CVaR estimate of constraint cost [batch, 1]."""
        logits = self.constraint_distribution(latents, actions, preferences, budgets, intents=intents)
        return self.cvar_constraint(logits)

    def lagrange_parameters(self) -> Iterable[nn.Parameter]:
        if self.dual_mode == "global" and self.global_lagrange_logit is not None:
            yield self.global_lagrange_logit
        if self.lagrange_head is not None:
            yield from self.lagrange_head.parameters()

    def lagrange(self, budgets: torch.Tensor, intents: torch.Tensor | None = None) -> torch.Tensor:
        if self.dual_mode == "fixed":
            return torch.full_like(budgets, self.fixed_dual_penalty)
        if self.dual_mode == "global":
            if self.global_lagrange_logit is None:
                raise RuntimeError("global_lagrange_logit is not initialized for global dual mode.")
            return F.softplus(self.global_lagrange_logit).view(1, 1).expand(budgets.shape[0], 1)
        if self.lagrange_head is None:
            raise RuntimeError(f"lagrange_head is not initialized for dual_mode={self.dual_mode!r}.")

        intents = self.zero_intent(budgets.shape[0], budgets.device, budgets.dtype) if intents is None else intents
        if self.dual_mode == "context":
            inputs = torch.cat([budgets, intents], dim=-1)
        elif self.dual_mode == "budget":
            inputs = budgets
        elif self.dual_mode == "belief":
            inputs = intents
        else:
            raise RuntimeError(f"Unsupported dual_mode={self.dual_mode!r}.")
        return F.softplus(self.lagrange_head(inputs))

    def frozen_copy(self) -> "BeliefConditionedConstrainedModel":
        replica = copy.deepcopy(self)
        replica.eval()
        for param in replica.parameters():
            param.requires_grad_(False)
        return replica


LatentConstrainedMoE = BeliefConditionedConstrainedModel
IntentEncoder = BeliefContextEncoder
ContextEncoder = BeliefContextEncoder


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    for target_param, source_param in zip(target.parameters(), source.parameters()):
        target_param.data.mul_(1.0 - tau).add_(source_param.data, alpha=tau)
