# LCMORL: History-Conditioned Belief for Constrained MORL under Drifting Preferences

## 1. Motivation

Most constrained multi-objective reinforcement learning (MORL) methods assume that the task specification is fully observed at decision time: the current preference vector is known, the feasible budget is fixed, and the safety trade-off can be controlled by a global penalty coefficient. This assumption is often too strong for realistic adaptive control. In many sequential decision problems, preference is not static but drifts over time, and feasibility is not a purely exogenous scalar but depends on recent interaction history, cost accumulation patterns, and latent task context.

This creates three coupled difficulties:

1. **Preference non-stationarity**. The scalarization target changes over time, so a policy trained only on the currently exposed preference can react myopically.
2. **Hidden feasibility state**. The relevant safety budget or cost tolerance may be partially observed, delayed, or noisy, and cannot always be recovered from the current state alone.
3. **Context-dependent safety trade-offs**. A single global Lagrange multiplier is too coarse when both preference and budget vary across time and across trajectories.

LCMORL is built around the thesis that **constrained online MORL under drifting preferences is better viewed as a partially observed control problem with hidden intent and hidden feasibility state**. The right object to infer is therefore not only the action value, but also a compact latent belief summarizing what the agent has recently experienced and what task it is effectively solving right now.

## 2. Core Story

The narrative of LCMORL is simple:

- the agent observes the current environment state \(s_t\),
- but the true decision context is governed by latent variables such as the current intent, preference drift, and budget/feasibility state,
- these latent variables are only partially recoverable from a short history of recent transitions,
- therefore the policy should not act only on \((s_t, w_t, b_t)\), but on a **history-conditioned belief** \(z_t\) that infers the hidden task context,
- and the trust placed on that belief should depend on **its uncertainty**.

In this view, the role of history is not merely to improve representation learning; it is the mechanism through which the agent reconstructs hidden task structure. The role of uncertainty is not merely to calibrate confidence; it decides how much the agent should rely on inferred intent versus currently observed task signals.

## 3. Main Novelty

The proposed method combines the following ideas into one constrained MORL framework:

1. **History-conditioned latent belief for MORL**. A variational belief encoder infers a latent intent variable from short transition histories rather than from the current state alone. The default implementation uses a GRU, while MLP, TCN, and Transformer encoders are also available for ablation.
2. **Uncertainty-gated fusion of observed and inferred task signals**. The model decodes inferred preferences and inferred budgets from the latent belief, then fuses them with observed task signals using uncertainty-dependent mixing weights.
3. **Context-aware constrained control**. The actor, critic, and learned cost model condition on the fused task context, while the dual safety mechanism conditions on the fused budget and latent intent. This makes the safety trade-off context-dependent rather than a single fixed scalar.
4. **Unified training of value, belief, dynamics, and safety**. A distributional multi-objective critic, a learned cost model, temporal latent prediction, belief supervision, and safety-constrained policy optimization are optimized jointly.

In the current implementation, LCMORL also includes several auxiliary extensions:

- a distributional constraint head that predicts a full cost distribution and exposes both mean cost and CVaR-style tail summaries,
- a preference-coverage curriculum based on UCB over simplex cells,
- an optional probing head for uncertainty-aware exploration,
- adaptive expansion of critic support for stable categorical value learning.

For a paper narrative, the **core method** is the first three items above. The auxiliary mechanisms can be presented as extensions or implementation refinements.

## 4. Problem Formulation

Let the environment produce a \(K\)-dimensional reward vector
\[
r_t \in \mathbb{R}^K,
\]
and let \(c_t \ge 0\) denote a scalar constraint cost. The decision problem is governed by a preference vector
\[
w_t \in \Delta^{K-1},
\]
and a budget
\[
b_t \in \mathbb{R}_{\ge 0},
\]
which may drift over time.

The agent seeks a policy maximizing the scalarized discounted return while respecting the budget:

\[
\max_{\pi} \ \mathbb{E}_{\pi}\left[\sum_{t=0}^{T-1}\gamma^t \, w_t^\top r_t \right]
\quad
\text{s.t.}
\quad
\mathbb{E}_{\pi}[c_t] \le b_t.
\]

In the code, \(c_t\) is a one-step constraint signal. It is read from `info["constraint"]`, `info["cost"]`, or `info["violation"]` when available; otherwise it is derived from configured negative reward dimensions or from a quadratic action-cost proxy. Evaluation reports mean per-step cost against the budget.

However, LCMORL assumes that the relevant task context is only partially observed. The agent has access to the current state \(s_t\), observed task signals \((w_t^{\text{obs}}, b_t^{\text{obs}})\), and a bounded history of recent transitions
\[
H_t = (\xi_{t-L}, \ldots, \xi_{t-1}),
\]
where each transition feature is
\[
\xi_t
=
\left[
s_t,\ a_t,\ r_t,\ w_t^{\text{obs}},\ c_t,\ b_t^{\text{obs}}
\right].
\]

In the implementation, the transition feature dimension is
\[
d_\xi = d_s + d_a + K + K + 2.
\]

The central modeling assumption is that hidden intent and hidden feasibility state can be reconstructed from \(H_t\).

## 5. Overview of the Algorithm

At each decision step, LCMORL executes the following pipeline:

1. Encode the current state \(s_t\) into a latent state representation \(e_t\).
2. Encode recent transition history \(H_t\) into a latent belief \(z_t\), with associated uncertainty.
3. Decode from \(z_t\) an inferred preference \(\hat w_t\) and an inferred budget \(\hat b_t\).
4. Fuse \((\hat w_t, \hat b_t)\) with \((w_t^{\text{obs}}, b_t^{\text{obs}})\) using uncertainty-dependent gates to obtain \((\tilde w_t, \tilde b_t)\).
5. Condition the actor, critic, and cost model on \((e_t, z_t, \tilde w_t, \tilde b_t)\), and condition the dual variable on \((z_t, \tilde b_t)\).

This yields a belief-conditioned constrained actor-critic architecture:

\[
\pi_\theta(a_t \mid s_t, H_t, w_t^{\text{obs}}, b_t^{\text{obs}})
\equiv
\pi_\theta(a_t \mid e_t, z_t, \tilde w_t, \tilde b_t).
\]

## 6. Detailed Method

### 6.1. History-Conditioned Belief Inference

LCMORL uses a configurable context encoder to summarize the recent history into a latent belief distribution:

\[
q_\phi(z_t \mid H_t)
=
\mathcal{N}\!\left(\mu_\phi(H_t), \operatorname{diag}(\sigma_\phi^2(H_t))\right).
\]

The default encoder is a GRU (`--belief-encoder gru`). The same interface can also use a flattened MLP, TCN, or Transformer encoder.

The encoder outputs:

- posterior mean \(\mu_t\),
- posterior log-variance \(\log \sigma_t^2\),
- posterior sample \(z_t\),
- scalar uncertainty
  \[
  u_t = \frac{1}{d_z} \sum_j \sigma_{t,j},
  \]
- and, in the current implementation, **per-objective uncertainty**
  \[
  u_{t,i}, \quad i=1,\dots,K.
  \]

The belief encoder is variational rather than deterministic for two reasons:

1. it explicitly models epistemic ambiguity in inferring intent from short histories,
2. it provides uncertainty estimates that can be used downstream to gate belief usage.

### 6.2. Decoding Hidden Preference and Budget

From the latent belief \(z_t\), the model decodes:

\[
\hat w_t = g_w(z_t),
\qquad
\hat b_t = g_b(z_t).
\]

In the implementation, the decoded preference is constrained to the simplex with a positive softplus transform followed by normalization:

\[
\hat w_t
=
\frac{
\operatorname{softplus}(g_w(z_t)) \odot m + \varepsilon m
}{
\mathbf{1}^\top\!\left(\operatorname{softplus}(g_w(z_t)) \odot m + \varepsilon m\right)
},
\]

where \(m \in \{0,1\}^K\) is an objective mask. The decoded budget is

\[
\hat b_t = \operatorname{softplus}(g_b(z_t)).
\]

Thus the belief acts as an implicit estimator of both latent intent and latent feasibility.

### 6.3. Uncertainty-Gated Fusion

The key architectural decision in LCMORL is that inferred task signals are **not** trusted uniformly. Instead, the model computes an uncertainty-aware mixing factor.

With a global uncertainty scalar, the conceptual fusion would be

\[
\alpha_t = \lambda \exp(-u_t),
\]

where \(\lambda \in [0,1]\) is a tunable intent mixing coefficient.

The current implementation uses per-objective uncertainty when available:

\[
\alpha_{t,i} = \lambda \exp(-u_{t,i}) \cdot \mathbf{1}[|H_t|>0].
\]

The fused preference is then

\[
\tilde w_t
=
\operatorname{Normalize}\!\left(
(1-\alpha_t)\odot w_t^{\text{obs}}
+
\alpha_t \odot \hat w_t
\right),
\]

where the normalization is simplex projection via positive renormalization under the objective mask.

For the budget, the implementation uses the average preference-mixing weight:

\[
\bar\alpha_t = \frac{1}{K} \sum_{i=1}^K \alpha_{t,i},
\]

and fuses budgets as

\[
\tilde b_t = (1-\bar\alpha_t)b_t^{\text{obs}} + \bar\alpha_t \hat b_t.
\]

When feasibility is disabled for an ablation, the implementation sets both inferred and fused budgets to zero and removes budget-aware control from the actor and critic inputs.

This design has an important interpretation: when history is absent or belief uncertainty is high, the policy falls back toward the observed preference and observed budget; when the belief is confident, it increasingly trusts the inferred latent task context.

### 6.4. State Latent and Temporal Dynamics

In parallel with intent inference, LCMORL learns a latent state representation
\[
e_t = f_{\text{enc}}(s_t),
\]
using a shared MLP encoder.

It also learns a latent transition model
\[
\hat e_{t+1} = f_{\text{dyn}}(e_t, a_t),
\]
implemented as a residual gated latent dynamics network:

\[
\hat e_{t+1}
=
\operatorname{LN}\!\left(
e_t + g_{\text{gate}}(e_t,a_t)\odot \Delta(e_t,a_t)
\right).
\]

This latent dynamics branch is not the main story of the method, but it provides temporal regularization and stabilizes representation learning for online RL.

### 6.5. Belief-Conditioned Actor

The actor conditions on the latent state, fused preference, fused budget, and inferred intent:

\[
\pi_\theta(a_t \mid e_t, \tilde w_t, \tilde b_t, z_t).
\]

The policy head outputs Gaussian parameters
\[
(\mu_\theta, \log \sigma_\theta) = f_\pi(e_t, \tilde w_t, \tilde b_t, z_t),
\]
followed by reparameterized sampling
\[
\tilde a_t = \mu_\theta + \sigma_\theta \odot \epsilon,
\qquad
\epsilon \sim \mathcal{N}(0,I),
\]
and a \(\tanh\) squashing transform
\[
a_t = \tanh(\tilde a_t).
\]

The log-density includes the standard squash correction:

\[
\log \pi_\theta(a_t \mid \cdot)
=
\log \mathcal{N}(\tilde a_t; \mu_\theta, \sigma_\theta^2)
- \sum_j \log(1-a_{t,j}^2 + \varepsilon).
\]

### 6.6. Distributional Multi-Objective Critic

LCMORL uses two distributional critics \(Q_1, Q_2\). Each critic predicts, for every objective \(i\), a categorical distribution over the current atom support
\[
\mathcal{Z} = \{z_1,\dots,z_N\},
\qquad
z_n \in [V_{\min}, V_{\max}].
\]

The support is initialized from `value_min` and `value_max`. When adaptive support is enabled, the implementation expands the symmetric support from observed episode-return scales.

For each objective, the critic outputs logits
\[
\ell_{j,i}(e_t,a_t,\tilde w_t,\tilde b_t,z_t), \qquad j \in \{1,2\},
\]
which define categorical probabilities
\[
p_{j,i,n} = \operatorname{softmax}(\ell_{j,i})_n.
\]

The expected per-objective values are

\[
Q_{j,i}(e_t,a_t,\tilde w_t,\tilde b_t,z_t) = \sum_{n=1}^N p_{j,i,n} z_n.
\]

Given a preference vector, the scalarized critic used for conservative target selection is

\[
Q_j^{\text{scal}}(s_t,a_t;\tilde w_t)
=
\sum_{i=1}^K \tilde w_{t,i} Q_{j,i}(e_t,a_t,\tilde w_t,\tilde b_t,z_t).
\]

The smaller of the two scalarized critics is used when constructing the next-step target, exactly as in clipped double Q-learning but now in the multi-objective setting.

### 6.7. Distributional Cost Model and Budget-Conditioned Dual

The safety branch predicts a cost distribution over atoms
\[
\mathcal{C} = \{c_1,\dots,c_M\},
\qquad
c_m \in [0, C_{\max}].
\]

It outputs logits
\[
\ell^c(e_t,a_t,\tilde w_t,\tilde b_t,z_t),
\]
defining probabilities \(p^c_m\). The mean predicted cost is

\[
\hat c_t = \mathbb{E}[c_t]
=
\sum_{m=1}^M p^c_m c_m.
\]

The implementation also exposes a CVaR-style tail estimate:

\[
\operatorname{CVaR}_\alpha(c_t)
=
\mathbb{E}[c_t \mid c_t \ge \operatorname{VaR}_\alpha(c_t)].
\]

In discrete form, LCMORL approximates this by normalizing the probability mass above the \(\alpha\)-quantile and averaging the corresponding atoms. Importantly, **the default actor and dual updates use the mean cost \(\hat c_t\)**; the CVaR estimate is available as a risk-sensitive diagnostic and extension point.

The dual safety variable is not a learned free scalar. It is a positive network conditioned on the fused budget and latent intent:

\[
\lambda_\psi(\tilde b_t, z_t)
=
\operatorname{softplus}(f_\lambda(\tilde b_t, z_t)).
\]

This makes the safety penalty adaptive to the inferred decision context.

### 6.8. Preference-Coverage Curriculum

LCMORL optionally uses a curriculum over the preference simplex. The simplex is discretized into cells \(u_i\), taken from the COLA preference grid when available, and each cell tracks visit counts and cumulative scalarized utility. The UCB score is

\[
\operatorname{score}_i
=
\bar R_i + C \sqrt{\frac{\log(N+1)}{n_i}},
\]

where \(N\) is the total number of visits and \(n_i\) is the visit count of cell \(i\). With probability `curriculum_prob`, the implementation samples a cell through a softmax over UCB scores and then adds a small Dirichlet perturbation around that cell center. Otherwise it samples preferences directly from the default preference sampler.

This component is useful for broad preference coverage, but it is auxiliary to the core belief-conditioned formulation.

### 6.9. Optional Uncertainty-Probing Head

The implementation also contains a probing head
\[
q_{\text{probe}}(e_t,a_t,\tilde w_t,\tilde b_t,z_t,u_t),
\]
which predicts future uncertainty reduction. Its purpose is to provide an exploration bonus favoring actions that are informative about the hidden intent/feasibility state.

Again, this is best viewed as an extension rather than the central conceptual contribution.

## 7. Training Objectives

Let \(\omega_n\) denote the importance weight of a replay sample (equal to \(1\) without prioritized replay). Let \(\kappa_t \in [0,1]\) denote the constraint warmup scale:

\[
\kappa_t =
\begin{cases}
1, & \text{if no warmup is used},\\[4pt]
\min\!\left(1,\frac{\text{env\_steps}}{T_{\text{warmup}}}\right), & \text{otherwise.}
\end{cases}
\]

### 7.1. Distributional Bellman Target

For next action \(a_{t+1}' \sim \pi_\theta(\cdot \mid s_{t+1}, H_{t+1}, \tilde w_t, \tilde b_t)\), LCMORL computes the conservative next critic by selecting the head with lower scalarized expected value:

\[
j^\star
=
\arg\min_{j\in\{1,2\}} Q_j^{\text{scal}}(s_{t+1}, a'_{t+1}; \tilde w_t).
\]

This matches the implementation: the next latent state comes from the target encoder, the next intent comes from the target belief encoder over the next-history window, and the same effective preference/fused budget from the sampled transition is used for the Bellman target.

For each objective \(i\), the target atoms are

\[
y_{i,n}
=
r_{t,i}
+
\gamma (1-d_t)\left(z_n - \alpha_H \log \pi_\theta(a'_{t+1}\mid \cdot)\right),
\]

where \(\alpha_H\) is the entropy coefficient. These atoms are projected back to the current support using the C51 projection operator \(\Pi_{\mathcal Z}\), yielding the target categorical distribution \(p^{\text{tar}}_{i}\).

### 7.2. Critic Loss

Each critic is trained with cross-entropy between the projected target distribution and the predicted logits, then weighted by the current preference:

\[
\mathcal{L}_{Q_1}
=
\mathbb{E}\left[
\omega
\sum_{i=1}^K
\tilde w_{t,i}
\operatorname{CE}\!\left(
p^{\text{tar}}_{i},\,
p_{1,i}
\right)
\right],
\]

\[
\mathcal{L}_{Q_2}
=
\mathbb{E}\left[
\omega
\sum_{i=1}^K
\tilde w_{t,i}
\operatorname{CE}\!\left(
p^{\text{tar}}_{i},\,
p_{2,i}
\right)
\right].
\]

The total critic loss is

\[
\mathcal{L}_{\text{critic}} = \mathcal{L}_{Q_1} + \mathcal{L}_{Q_2}.
\]

### 7.3. Latent Temporal Loss

The latent dynamics model is trained to predict the next latent state:

\[
\mathcal{L}_{\text{dyn}}
=
\mathbb{E}\left[
\left\|
f_{\text{dyn}}(e_t,a_t) - e_{t+1}^{-}
\right\|_2^2
\right],
\]

where \(e_{t+1}^{-}\) is the target encoder output detached from gradient flow.

If contrastive learning is enabled, LCMORL also uses an InfoNCE-style loss. Let \(p(\cdot)\) denote the temporal projector. Then

\[
\mathcal{L}_{\text{ctr}}
=
\frac{1}{2}
\left(
\operatorname{CE}\!\left(\frac{p(\hat e_{t+1}) p(e_{t+1}^{-})^\top}{\tau_{\text{ctr}}}, I\right)
+
\operatorname{CE}\!\left(\frac{p(e_{t+1}^{-}) p(\hat e_{t+1})^\top}{\tau_{\text{ctr}}}, I\right)
\right).
\]

The temporal regularizer is

\[
\mathcal{L}_{\text{temp}}
=
\lambda_{\text{dyn}} \mathcal{L}_{\text{dyn}}
+
\lambda_{\text{ctr}} \mathcal{L}_{\text{ctr}}.
\]

### 7.4. Belief and Context Losses

The belief branch is supervised to reconstruct the observed task specification and to predict the next intent state.

Preference reconstruction:

\[
\mathcal{L}_{\text{pref}}
=
\mathbb{E}\left[\|\hat w_t - w_t^{\text{obs}}\|_2^2\right].
\]

Budget reconstruction, only when feasibility is enabled:

\[
\mathcal{L}_{\text{budget}}
=
\mathbb{E}\left[\|\hat b_t - b_t^{\text{obs}}\|_2^2\right].
\]

Intent transition prediction:

\[
\mathcal{L}_{\text{trans}}
=
\mathbb{E}\left[
\left\|
f_{\text{trans}}(z_t, \xi_t) - \mu^-_{t+1}
\right\|_2^2
\right],
\]

where \(\mu^-_{t+1}\) is the target belief mean of the next history.

Variational regularization:

\[
\mathcal{L}_{\text{KL}}
=
\mathbb{E}\left[
\operatorname{KL}\!\left(
q_\phi(z_t \mid H_t)
\middle\|
\mathcal{N}(0,I)
\right)
\right].
\]

The probing target is the positive part of the uncertainty drop:

\[
y_t^{\text{probe}} = [u_t - u^-_{t+1}]_+,
\]

and the probe loss is

\[
\mathcal{L}_{\text{probe}}
=
\mathbb{E}\left[
\omega
\left\|
q_{\text{probe}}(\cdot) - y_t^{\text{probe}}
\right\|_2^2
\right].
\]

The full context loss is

\[
\mathcal{L}_{\text{context}}
=
\lambda_{\text{intent}}
\left(
\mathcal{L}_{\text{pref}}
+
\mathcal{L}_{\text{budget}}
\right)
+
\lambda_{\text{trans}} \mathcal{L}_{\text{trans}}
+
\beta_{\text{KL}} \mathcal{L}_{\text{KL}}
+
\mathcal{L}_{\text{probe}}.
\]

### 7.5. Constraint Distribution Loss

The scalar cost target \(c_t\) is softly discretized onto the cost support \(\mathcal C\), yielding a target categorical distribution \(p^c_{\text{tar}}\). The constraint-model loss is

\[
\mathcal{L}_{\text{cons}}
=
\mathbb{E}\left[
\omega \,
\operatorname{CE}\!\left(
p^c_{\text{tar}},\,
p^c_\theta
\right)
\right].
\]

This trains the full cost distribution, not only its mean.

### 7.6. Actor Objective

The actor uses the fused preference and fused budget, and minimizes

\[
\mathcal{L}_{\text{actor}}
=
\mathbb{E}\Big[
\omega \big(
\alpha_H \log \pi_\theta(a_t\mid \cdot)
- V_{\text{MO}}(s_t,a_t)
+
\kappa_t \lambda_\psi(\tilde b_t,z_t) [\hat c_t(a_t)-\tilde b_t]_+
+
\kappa_t \eta [\tau_b \tilde b_t - \hat c_t(a_t)]_+
- \beta_q u_t q_{\text{probe}}(\cdot)
\big)
\Big],
\]

where

\[
V_{\text{MO}}(s_t,a_t)
=
\tilde w_t^\top
\min\{Q_1(e_t,a_t,\tilde w_t,\tilde b_t,z_t), Q_2(e_t,a_t,\tilde w_t,\tilde b_t,z_t)\},
\]

\(\hat c_t(a_t)\) is the **expected** cost predicted by the distributional constraint head,
\(\eta\) is the budget-utilization coefficient,
\(\tau_b\) is the target budget-utilization fraction, and
\(\beta_q\) is the active-query coefficient.

This objective has a clear interpretation:

- the entropy term preserves stochastic exploration,
- the scalarized critic encourages preference-aligned return,
- the dual penalty prevents expected cost from exceeding the fused budget,
- the utilization term discourages overly conservative solutions that fail to use available safety budget,
- the probing bonus encourages actions that reveal hidden task structure.

### 7.7. Dual Update

The context-dependent Lagrange multiplier is trained by dual ascent, implemented as minimization of

\[
\mathcal{L}_{\lambda}
=
-
\mathbb{E}\left[
\omega\,
\lambda_\psi(\tilde b_t,z_t)
\left(
\hat c_t(a_t)-\tilde b_t
\right)
\right].
\]

Because \(\lambda_\psi\) is parameterized with a softplus output, it remains nonnegative by construction. In the implementation, the dual update is skipped when feasibility is disabled or no constraint source is active; the actor uses the current dual value detached from the actor gradient.

### 7.8. Total Main Objective

The full optimization of the shared representation/value branch is

\[
\mathcal{L}_{\text{main}}
=
\mathcal{L}_{\text{critic}}
+
\mathcal{L}_{\text{temp}}
+
\mathcal{L}_{\text{context}}
+
\kappa_t \lambda_{\text{cons}} \mathcal{L}_{\text{cons}}.
\]

Concretely, the update order in the implementation is:

1. update the shared model using \(\mathcal{L}_{\text{main}}\),
2. update the actor using \(\mathcal{L}_{\text{actor}}\),
3. update the dual network using \(\mathcal{L}_{\lambda}\),
4. softly update the target encoder, dynamics, belief/context modules, probe head, and critic heads.

If enabled, PCGrad can be used between the critic loss and the regularizer loss in step 1.

## 8. Preference and Budget Drift During Training

LCMORL does not train only on fixed task specifications. During rollout, it explicitly refreshes preference and budget according to configurable schedules:

- **episode mode**: keep preference fixed throughout an episode,
- **step mode**: resample preference at refresh points,
- **drift mode**: blend the current preference with a newly sampled one.

In drift mode:

\[
w_{t+1}^{\text{obs}}
=
\operatorname{Normalize}\!\left(
(1-\rho_w) w_t^{\text{obs}}
+
\rho_w \bar w_t
\right),
\qquad
\bar w_t \sim \operatorname{Dir}(\mathbf{1}),
\]

and, if dynamic budget is enabled,

\[
b_{t+1}^{\text{obs}}
=
(1-\rho_b) b_t^{\text{obs}} + \rho_b \bar b_t.
\]

This is essential to the paper story: the method is not only evaluated under drift, but trained in a regime where latent task inference is necessary.

## 9. Algorithm Summary

### Algorithm 1: LCMORL

For each environment step:

1. Observe \(s_t\), \(w_t^{\text{obs}}\), \(b_t^{\text{obs}}\), and history \(H_t\).
2. Infer belief \(q_\phi(z_t \mid H_t)\), decode \((\hat w_t, \hat b_t)\).
3. Fuse observed and inferred task signals to obtain \((\tilde w_t, \tilde b_t)\).
4. Sample action \(a_t \sim \pi_\theta(\cdot \mid e_t, z_t, \tilde w_t, \tilde b_t)\).
5. Execute \(a_t\), receive \(r_t\), \(c_t\), next state \(s_{t+1}\).
6. Build transition feature \(\xi_t=[s_t,a_t,r_t,w_t^{\text{obs}},c_t,b_t^{\text{obs}}]\) and append to history.
7. Store the transition, history window, and next-history window in replay.
8. Sample a minibatch and optimize:
   - distributional multi-objective critics,
   - latent dynamics and optional contrastive objective,
   - belief reconstruction and transition losses,
   - distributional cost model,
   - actor,
   - context-dependent dual variable.
9. Soft-update the target encoder, dynamics, belief/context modules, probe head, and critic heads.

## 10. What Should Be Presented as the Core Paper Contribution

For an academic paper, the cleanest presentation is:

### Core method

1. **POMDP view of drifting constrained MORL**.
2. **History-conditioned latent belief over hidden intent and hidden feasibility state**.
3. **Uncertainty-gated fusion of observed and inferred preference/budget**.
4. **Belief-conditioned constrained actor-critic with a context-dependent dual variable**.

### Supporting implementation components

1. latent dynamics regularization,
2. contrastive temporal alignment,
3. preference-coverage curriculum,
4. probing bonus,
5. distributional cost modeling and CVaR diagnostics.

This separation is important. The conceptual novelty is strongest when the paper argues that **history is needed because preference and feasibility are partially observed**, and that **uncertainty-gated belief fusion is the mechanism that makes latent inference useful rather than brittle**.

## 11. Concise Paper-Style Summary

LCMORL formulates constrained MORL with drifting preferences as a partially observed decision problem. Instead of conditioning the policy only on the current state and exposed task specification, it learns a history-conditioned latent belief that infers hidden intent and feasible budget state from recent transitions. The inferred preference and budget are fused with observed task signals through uncertainty-aware gates, and the resulting context is consumed by a constrained actor-critic with a budget-conditioned dual variable. This yields an adaptive controller that can react to preference drift while maintaining feasibility, and that unifies value learning, belief inference, latent temporal modeling, and constrained policy optimization within a single training framework.
