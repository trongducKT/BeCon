from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

try:
    from .trainer import LatentConstrainedMoETrainer, TrainerConfig
    from .wandb_utils import init_wandb_run
except ImportError:  # pragma: no cover - allows `python BECON/main.py`
    from trainer import LatentConstrainedMoETrainer, TrainerConfig
    from wandb_utils import init_wandb_run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Belief-conditioned constrained MORL trainer with active latent intent inference")
    parser.add_argument("--env-id", "--env_id", dest="env_id", type=str, required=True, help="BECON environment id, e.g. MO-Hopper-v2")
    parser.add_argument("--total-steps", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--memory-size", type=int, default=1000000)
    parser.add_argument("--start-steps", type=int, default=10000)
    parser.add_argument("--updates-per-step", type=int, default=1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--actor-lr", type=float, default=3e-4)
    parser.add_argument("--main-lr", type=float, default=3e-4)
    parser.add_argument("--lagrange-lr", type=float, default=1e-4)
    parser.add_argument("--entropy-coef", type=float, default=0.2)
    parser.add_argument("--latent-coef", type=float, default=1.0)
    parser.add_argument("--contrastive-coef", type=float, default=0.1)
    parser.add_argument("--contrastive-temperature", type=float, default=0.1)
    parser.add_argument("--projector-dim", type=int, default=64)
    parser.add_argument("--constraint-coef", type=float, default=1.0)
    parser.add_argument("--constraint-warmup-steps", type=int, default=0, help="Linearly ramp constraint losses and dual updates over this many environment steps.")
    parser.add_argument("--budget-utilization-coef", type=float, default=0.0, help="Penalty weight for under-using the available budget on constrained tasks.")
    parser.add_argument("--budget-utilization-target", type=float, default=0.9, help="Target fraction of budget to utilize before underuse penalty is applied.")
    parser.add_argument(
        "--dual-mode",
        choices=("context", "global", "budget", "belief", "fixed"),
        default="context",
        help="Lagrange multiplier parameterization for context-dependent dual ablations.",
    )
    parser.add_argument("--fixed-dual-penalty", type=float, default=1.0, help="Penalty value used when --dual-mode=fixed.")
    parser.add_argument("--num-atoms", type=int, default=51)
    parser.add_argument("--value-min", type=float, default=-500.0)
    parser.add_argument("--value-max", type=float, default=500.0)
    parser.add_argument("--adaptive-value-support", dest="adaptive_value_support", action="store_true", default=True, help="Expand critic support from observed return scales during training.")
    parser.add_argument("--static-value-support", dest="adaptive_value_support", action="store_false", help="Keep critic support fixed to value-min/value-max.")
    parser.add_argument("--adaptive-value-margin", type=float, default=0.25, help="Extra margin used when expanding the critic support.")
    parser.add_argument("--use-pcgrad", action="store_true", default=False)
    parser.add_argument("--prioritized-replay", action="store_true", default=False)
    parser.add_argument("--per-alpha", type=float, default=0.6)
    parser.add_argument("--per-beta-start", type=float, default=0.4)
    parser.add_argument("--per-beta-frames", type=int, default=100000)
    parser.add_argument("--budget", type=float, default=0.0)
    parser.add_argument("--constraint-indices", type=int, nargs="*", default=(), help="Reward indices to interpret as proxy constraint signals.")
    parser.add_argument("--action-cost-coef", type=float, default=0.0, help="Fallback constraint = coef * mean(action^2) when env does not expose cost.")
    parser.add_argument("--disable-feasibility", action="store_true", default=False, help="Disable budget-aware / constraint-aware control for ablations.")
    parser.add_argument("--preference-mode", choices=("episode", "step", "drift"), default="drift")
    parser.add_argument("--preference-refresh-steps", type=int, default=50)
    parser.add_argument("--preference-drift", type=float, default=0.2)
    parser.add_argument("--dynamic-budget", action="store_true", default=False)
    parser.add_argument("--budget-min", type=float, default=None)
    parser.add_argument("--budget-max", type=float, default=None)
    parser.add_argument("--budget-refresh-steps", type=int, default=50)
    parser.add_argument("--budget-drift", type=float, default=0.2)
    parser.add_argument("--preference-observation-noise", type=float, default=0.0, help="Gaussian std applied to observed preferences; hidden preference remains the training/eval target.")
    parser.add_argument("--budget-observation-delay", type=int, default=0, help="Number of environment steps by which the observed budget lags the hidden budget.")
    parser.add_argument("--budget-observation-noise", type=float, default=0.0, help="Gaussian std applied to the observed delayed budget.")
    parser.add_argument("--history-length", type=int, default=8)
    parser.add_argument("--belief-encoder", choices=("gru", "mlp", "tcn", "transformer"), default="gru")
    parser.add_argument("--belief-transformer-heads", type=int, default=4)
    parser.add_argument("--belief-transformer-layers", type=int, default=2)
    parser.add_argument("--belief-tcn-layers", type=int, default=2)
    parser.add_argument("--belief-tcn-kernel-size", type=int, default=3)
    parser.add_argument("--intent-dim", type=int, default=64)
    parser.add_argument("--disable-intent", action="store_true", default=False)
    parser.add_argument("--intent-mix", type=float, default=0.5)
    parser.add_argument(
        "--fusion-mode",
        choices=("uncertainty", "fixed", "shuffled_uncertainty", "recurrent_concat"),
        default="uncertainty",
        help=(
            "How to use history belief with observed task signals. 'fixed' removes uncertainty dependence, "
            "'shuffled_uncertainty' permutes gate uncertainty across a batch, and 'recurrent_concat' feeds "
            "GRU(H_t) with the observed descriptor without decoding/fusion."
        ),
    )
    parser.add_argument("--intent-coef", type=float, default=1.0)
    parser.add_argument("--intent-transition-coef", type=float, default=0.5)
    parser.add_argument("--belief-kl-coef", type=float, default=1e-3)
    parser.add_argument("--active-query-coef", type=float, default=0.1)
    parser.add_argument("--log-interval", type=int, default=1000)
    parser.add_argument("--eval-interval", type=int, default=10000)
    parser.add_argument("--save-interval", type=int, default=20000)
    parser.add_argument("--eval-preferences", type=int, default=24)
    parser.add_argument("--eval-episodes", type=int, default=3)
    parser.add_argument("--eval-preference-scheme", choices=("cola", "becon"), default="cola")
    parser.add_argument("--disable-story-eval", action="store_true", default=False, help="Disable drift/story-focused evaluation alongside the standard Pareto-front evaluation.")
    parser.add_argument("--story-eval-episodes", type=int, default=1, help="Number of drift-focused story evaluation episodes per checkpoint.")
    parser.add_argument("--story-eval-adaptation-window", type=int, default=10, help="Number of steps after a preference/budget change used when measuring adaptation quality.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--cuda", dest="use_cuda", action="store_true")
    parser.add_argument("--cpu", dest="use_cuda", action="store_false")
    parser.add_argument("--cuda-device", "--cuda_device", dest="cuda_device", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default="./BECON/results")
    parser.add_argument("--wandb-project", type=str, default="BECON")
    parser.add_argument("--wandb-name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--progress", dest="show_progress", action="store_true", default=True, help="Show a tqdm progress bar when running in an interactive terminal.")
    parser.add_argument("--no-progress", dest="show_progress", action="store_false", help="Disable the tqdm progress bar.")
    # P3: CVaR distributional constraint
    parser.add_argument("--cvar-alpha", type=float, default=0.9, help="CVaR confidence level for distributional constraint (0=mean, 1=max).")
    parser.add_argument("--num-cost-atoms", type=int, default=51, help="Number of atoms in the distributional constraint support.")
    parser.add_argument("--cost-max", type=float, default=1.0, help="Upper bound of the cost support for distributional constraint.")
    # P2: preference coverage curriculum
    parser.add_argument("--curriculum-prob", type=float, default=0.3, help="Probability of using UCB curriculum sampling instead of uniform Dirichlet.")
    parser.add_argument("--curriculum-ucb-coef", type=float, default=1.0, help="UCB exploration coefficient for preference coverage curriculum.")
    parser.set_defaults(use_cuda=None)
    return parser.parse_args()


def build_config(args: argparse.Namespace, device: str) -> TrainerConfig:
    return TrainerConfig(
        env_id=args.env_id,
        total_steps=args.total_steps,
        batch_size=args.batch_size,
        memory_size=args.memory_size,
        start_steps=args.start_steps,
        updates_per_step=args.updates_per_step,
        gamma=args.gamma,
        tau=args.tau,
        latent_dim=args.latent_dim,
        actor_lr=args.actor_lr,
        main_lr=args.main_lr,
        lagrange_lr=args.lagrange_lr,
        entropy_coef=args.entropy_coef,
        latent_coef=args.latent_coef,
        contrastive_coef=args.contrastive_coef,
        contrastive_temperature=args.contrastive_temperature,
        projector_dim=args.projector_dim,
        constraint_coef=args.constraint_coef,
        constraint_warmup_steps=args.constraint_warmup_steps,
        budget_utilization_coef=args.budget_utilization_coef,
        budget_utilization_target=args.budget_utilization_target,
        dual_mode=args.dual_mode,
        fixed_dual_penalty=args.fixed_dual_penalty,
        num_atoms=args.num_atoms,
        value_min=args.value_min,
        value_max=args.value_max,
        adaptive_value_support=args.adaptive_value_support,
        adaptive_value_margin=args.adaptive_value_margin,
        use_pcgrad=args.use_pcgrad,
        prioritized_replay=args.prioritized_replay,
        per_alpha=args.per_alpha,
        per_beta_start=args.per_beta_start,
        per_beta_frames=args.per_beta_frames,
        budget=args.budget,
        constraint_indices=tuple(args.constraint_indices),
        action_cost_coef=args.action_cost_coef,
        use_feasibility=not args.disable_feasibility,
        preference_mode=args.preference_mode,
        preference_refresh_steps=args.preference_refresh_steps,
        preference_drift=args.preference_drift,
        dynamic_budget=args.dynamic_budget,
        budget_min=args.budget_min,
        budget_max=args.budget_max,
        budget_refresh_steps=args.budget_refresh_steps,
        budget_drift=args.budget_drift,
        preference_observation_noise=args.preference_observation_noise,
        budget_observation_delay=args.budget_observation_delay,
        budget_observation_noise=args.budget_observation_noise,
        history_length=args.history_length,
        belief_encoder=args.belief_encoder,
        belief_transformer_heads=args.belief_transformer_heads,
        belief_transformer_layers=args.belief_transformer_layers,
        belief_tcn_layers=args.belief_tcn_layers,
        belief_tcn_kernel_size=args.belief_tcn_kernel_size,
        intent_dim=args.intent_dim,
        use_intent=not args.disable_intent,
        intent_mix=args.intent_mix,
        fusion_mode=args.fusion_mode,
        intent_coef=args.intent_coef,
        intent_transition_coef=args.intent_transition_coef,
        belief_kl_coef=args.belief_kl_coef,
        active_query_coef=args.active_query_coef,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        eval_preferences=args.eval_preferences,
        eval_episodes=args.eval_episodes,
        eval_preference_scheme=args.eval_preference_scheme,
        use_story_eval=not args.disable_story_eval,
        story_eval_episodes=args.story_eval_episodes,
        story_eval_adaptation_window=args.story_eval_adaptation_window,
        device=device,
        output_dir=args.output_dir,
        seed=args.seed,
        cvar_alpha=args.cvar_alpha,
        num_cost_atoms=args.num_cost_atoms,
        cost_max=args.cost_max,
        curriculum_prob=args.curriculum_prob,
        curriculum_ucb_coef=args.curriculum_ucb_coef,
        show_progress=args.show_progress,
    )


def resolve_device(args: argparse.Namespace) -> str:
    device = args.device
    if args.use_cuda is True:
        if torch.cuda.is_available():
            device = f"cuda:{args.cuda_device}"
        else:
            print("CUDA was requested but is not available. Falling back to CPU.")
            device = "cpu"
    elif args.use_cuda is False:
        device = "cpu"
    elif device == "auto":
        device = f"cuda:{args.cuda_device}" if torch.cuda.is_available() else "cpu"
    return device


def main() -> None:
    args = parse_args()
    device = resolve_device(args)
    config = build_config(args, device)
    run_name = args.wandb_name or f"BECON_env_{args.env_id}_seed_{args.seed}_pref_{args.preference_mode}"
    wandb_run = init_wandb_run(project=args.wandb_project, name=run_name, config=asdict(config))
    trainer = LatentConstrainedMoETrainer(config=config, workspace_root=Path(__file__).resolve().parents[1], wandb_run=wandb_run)
    trainer.train()


if __name__ == "__main__":
    main()
