# BECON: Belief-Conditioned Constrained MORL with Active Latent Intent Inference

`BECON` is an **online single-task** MORL learner for settings where the current preference vector is not a sufficient task descriptor. In drifting-preference environments, the agent must make decisions from three incomplete signals at once:

- the instantaneous preference may be noisy or only locally informative
- the user's persistent intent is latent and must be inferred from recent interaction history
- the feasible region is shaped by a budget or safety constraint, so not every preferred trade-off is executable

The central view behind `BECON` is therefore:

> In online constrained MORL, the core difficulty is belief formation over latent user intent before control.

Instead of treating the observed preference as the full task, `BECON` now learns a short-horizon **belief state** over latent control context from interaction history and uses it to shape effective preference estimation, cost-aware value prediction, and budget-feasible policy optimization. The actor is additionally trained with an uncertainty-weighted probing bonus so that high-uncertainty belief states encourage actions that reduce latent intent ambiguity.

This repository keeps a standalone MuJoCo-style MORL codebase inside `BECON/`, including local environments and evaluation utilities, while extending the earlier scaffold with latent context inference, dynamic preference shifts, and feasibility-aware decision making.

## Problem

We consider online multi-objective reinforcement learning with:

- vector-valued rewards
- non-stationary user preferences that may change during rollout
- budget or safety constraints that make parts of the preference space infeasible
- partial observability over the user's persistent intent

Under this setting, conditioning a policy only on the current preference can be insufficient. Two identical environment states with the same instantaneous preference may still require different actions if they arise from different recent preference trajectories or different feasible operating regimes. `BECON` addresses this by augmenting control with a latent belief inferred from short interaction history.

## Method

`BECON` combines three ideas into one online learning pipeline:

1. `Belief-conditioned context inference`
The model encodes recent transition history into a posterior belief over latent context rather than a single point estimate. The belief state captures both an inferred latent intent sample and its uncertainty, which is critical when history is short or preference drift is ambiguous.

2. `Feasibility-aware control`
The inferred belief is decoded into effective preference and budget signals, which are fused with observed preference information before policy and value updates. Actor, critic, and cost prediction are all conditioned on this fused control context so the learned policy can track both utility and feasibility.

3. `Active latent intent inference`
The actor receives an uncertainty-weighted probing bonus through a learned information-gain head. When the belief is uncertain, the policy is encouraged to choose actions that are not only high-utility but also informative about latent intent.

4. `Robust shared optimization`
A shared latent state model, residual latent dynamics, contrastive temporal learning, optional prioritized replay, distributional critics, and optional PCGrad-style gradient surgery support stable online optimization under conflicting objectives and non-uniform replay data.

## Contributions

The codebase currently supports the following paper-style claims:

- `Belief-conditioned latent context inference` for online MORL with drifting preferences, where the current preference vector is treated as an incomplete task signal rather than a sufficient descriptor.
- `Active latent intent inference` through an uncertainty-weighted probing objective that rewards information-seeking behavior when posterior belief is uncertain.
- `Budget-aware effective preference control`, where the policy and critics act on a fused context that couples inferred intent with feasibility under a budget constraint.
- `A unified online training pipeline` that combines latent representation learning, belief tracking, distributional multi-objective critics, and feasible-front evaluation in a standalone MORL implementation.

## Algorithm Identity

The current implementation is closest to:

`Belief-Conditioned Constrained MORL with Active Latent Intent Inference`

Short names you can use in notes or slides:

- `BECON`
- `Belief-BECON`
- `BC-Active-MORL`

## Narrative-Aligned Components

- `Shared state encoder`: learns a reusable latent state for the online replay stream.
- `Latent transition model`: predicts next latent states with residual dynamics and contrastive temporal supervision.
- `Belief encoder`: infers a posterior belief over latent control context from short transition histories.
- `Belief decoder`: predicts hidden preference and budget signals from a sampled latent belief.
- `Belief-conditioned actor/critic`: conditions policy and value prediction on latent state, effective preference, budget, and sampled latent belief.
- `Active probe head`: predicts information gain and supplies an uncertainty-weighted probing bonus to the actor.
- `Distributional objective critic`: predicts categorical return distributions per objective instead of only mean values.
- `Feasibility module`: predicts cost / violation and enforces budget-aware behavior through a learned Lagrange multiplier.
- `Gradient conflict mitigation`: optional PCGrad-style surgery across shared optimization components.

## Online Training Behavior

Compared with the earlier scaffold, the trainer now:

- stores a per-transition `budget` in replay
- stores short history windows for latent context inference
- supports prioritized replay with importance weighting
- conditions actor / critic / constraint prediction on `budget` and inferred context
- supports `episode`, `step`, and `drift` preference update modes
- supports dynamic budget refresh during rollout
- reports both unconstrained and feasible-front evaluation metrics
- runs without importing runtime code from external baseline directories
- uses `COLA`-style evaluation preference grids by default so cross-method testing stays aligned

## Suggested Internal Renames

If you want the code structure to match the narrative more closely, the most useful renames are:

- `IntentEncoder` -> `ContextEncoder`
- `infer_intent(...)` -> `infer_context(...)`
- `preference_head` -> `context_preference_head`
- `budget_head` -> `context_budget_head`
- `intent_transition` -> `context_transition`
- `use_intent` -> `use_context`
- `intent_mix` -> `context_mix`
- `intent_loss` -> `context_loss`
- `intent_transition_loss` -> `context_dynamics_loss`
- `belief_kl_loss` is the new posterior regularizer
- `probe_loss` is the new active inference supervision term
- `LatentConstrainedMoETrainer` -> `LatentContextConstrainedTrainer`
- `LatentConstrainedMoE` -> `LatentContextConstrainedModel`

## Main Entry

From the workspace root:

```bash
python -m BECON.main \
  --env-id MO-Ant-2d \
  --cuda \
  --cuda-device 0 \
  --total-steps 100000 \
  --prioritized-replay \
  --use-pcgrad \
  --num-atoms 51 \
  --contrastive-coef 0.1 \
  --constraint-coef 1.0 \
  --history-length 8 \
  --intent-dim 64 \
  --intent-mix 0.5 \
  --intent-coef 1.0 \
  --intent-transition-coef 0.5 \
  --belief-kl-coef 1e-3 \
  --active-query-coef 0.1 \
  --budget 0.05 \
  --dynamic-budget \
  --budget-min 0.02 \
  --budget-max 0.08 \
  --preference-mode drift \
  --preference-refresh-steps 50 \
  --preference-drift 0.2
```

You can also run from inside `BECON/`:

```bash
python main.py --env_id MO-Ant-2d --cuda --cuda-device 0
```

Interactive runs show a `tqdm` progress bar with percentage, completed
environment steps, speed, and ETA. Disable it when you want plain logs:

```bash
python -m BECON.main --env-id MO-Ant-2d --no-progress
```

## Ablation Runs

Use the bundled launcher for paper-style ablations:

```bash
bash experiments/run_becon_ablation.sh core
bash experiments/run_becon_ablation.sh stabilizers
```

The `core` suite targets the main novelty claims:

- `full`
- `no_intent`
- `no_active_query`
- `no_belief_kl`
- `no_intent_transition`
- `no_feasibility`
- `static_pref`

The `stabilizers` suite isolates optimization helpers:

- `full`
- `no_pcgrad`
- `no_per`

Run the same suite across multiple environments and seeds:

```bash
ENV_IDS="MO-Ant-2d MO-Ant-4d" \
SEEDS="1 2 3" \
TOTAL_STEPS=200000 \
DEVICE=cuda:0 \
bash experiments/run_becon_ablation.sh core
```

For constrained ablations of the budget-aware component:

```bash
BUDGET=0.05 ACTION_COST_COEF=0.05 DEVICE=cuda:0 bash experiments/run_becon_ablation.sh no_feasibility
```

Summarize all finished runs into CSV / Markdown:

```bash
python experiments/summarize_becon_ablation.py --root ./comparison_runs/ablation/becon
```

## Hidden Intent Stress Test

To test whether the belief module recovers latent intent when observed signals
are unreliable, run:

```bash
bash experiments/run_hidden_intent_inference.sh
```

The runner uses three datasets by default:

- `MO-HalfCheetah-2d`
- `MO-Ant-4d`
- `MO-HalfCheetah-5d`

It keeps a clean hidden preference and hidden budget internally, but passes a
noisy observed preference and delayed observed budget to the policy:

```bash
BECON_PREFERENCE_OBSERVATION_NOISE=0.15 \
BECON_BUDGET_OBSERVATION_DELAY=20 \
bash experiments/run_hidden_intent_inference.sh
```

The summary table reports whether `belief_feasible` reduces
`story_full_fused_pref_l1` and `story_full_fused_budget_mae` relative to the
observed-signal error, and whether it improves `story_history_gain` over
`observed_only` / `no_history_belief`.

## Evaluation Outputs

Each evaluation writes `eval_step_<step>.json` under the chosen output directory with:

- `hv`
- `ut`
- `ed`
- `front_size`
- `mean_cost`
- `violation_rate`
- `feasible_hv`
- `feasible_ut`
- `feasible_front_size`

The file also stores raw preference-grid returns and mean costs for later analysis.

## Cross-Algorithm Comparison

This workspace now includes a standardized comparison path for:

- `BECON`
- `COLA`
- `Q-Pensieve`
- `C-MORL`

All four methods are exported into the same result format:

- `test_config.json`
- `eval_step_<step>.json`

with the same high-level metrics:

- `hv`
- `ut`
- `ed`
- `front_size`
- `budget`
- `mean_cost`
- `violation_rate`
- `feasible_hv`
- `feasible_ut`
- `feasible_front_size`

### Comparison Protocol

The standardized comparison uses one shared constrained metric across methods:

- `constraint(s, a) = action_cost_coef * mean(a^2)`

This choice is deliberate:

- it is available for all four codebases without changing their native environment reward definitions
- it allows `BECON` to optimize an explicit constraint through its budget-aware training path
- it allows `COLA`, `Q-Pensieve`, and `C-MORL` to be evaluated under the same safety budget even if they are not intrinsically constrained methods

In the constrained scenario, all methods are evaluated under the same:

- preference grid
- evaluation episode count
- budget
- action-cost coefficient

### Environment Mapping

The compare scripts use equivalent 2-objective Ant tasks for each codebase:

- `BECON`: `MO-Ant-2d`
- `COLA`: `MO-Ant-2d`
- `Q-Pensieve`: `MO_ant-v0`
- `C-MORL`: `mo-ant-2d-v4`

These environment ids differ because the original repositories use different local registration conventions, but the scripts keep reward dimensionality and evaluation protocol aligned.

### Experiment Scripts

Two comparison scripts are available under [experiments](/home/admin_wsl/morl/experiments):

- [run_compare_normal.sh](/home/admin_wsl/morl/experiments/run_compare_normal.sh): standard general MORL comparison with `budget=0.0` and `action_cost_coef=0.0`
- [run_compare_constrained.sh](/home/admin_wsl/morl/experiments/run_compare_constrained.sh): constrained comparison with common budgeted action cost

Run them from the workspace root:

```bash
bash experiments/run_compare_normal.sh
bash experiments/run_compare_constrained.sh
```

Useful overrides:

```bash
SEED=2 DEVICE=cuda:0 TOTAL_STEPS=200000 bash experiments/run_compare_normal.sh
BUDGET=0.05 ACTION_COST_COEF=0.05 DEVICE=cuda:0 bash experiments/run_compare_constrained.sh
```

Outputs are written under:

- `./comparison_runs/normal/...`
- `./comparison_runs/constrained/...`

Each algorithm gets its own subdirectory with standardized JSON evaluation files.

`Q-Pensieve` writes `results/test_config.json`, periodic `results/eval_step_*.json`, and checkpoint bundles under `logs/model/checkpoint_<step>.pt`; [eval_checkpoint.py](/home/admin_wsl/morl/Q-Pensieve/eval_checkpoint.py) can re-evaluate a saved checkpoint on the common preference grid.

`C-MORL` now writes standardized `results/test_config.json` and `results/eval_step_*.json` during training, while still preserving its native Pareto archives under `init/`, intermediate iteration folders, and `final/`. [export_eval.py](/home/admin_wsl/morl/C-MORL/export_eval.py) can also backfill standardized JSON files from existing archived runs.

## Suggested Comparison Table

For the paper-style evaluation of the proposed algorithm, compare:

- `full`: belief-conditioned control + active query + feasibility-aware optimization + drift preference
- `recurrent_concat`: removes task decoding and fusion; feeds the history belief with the observed descriptor
- `fixed_alpha_fusion`: replaces uncertainty-gated fusion with a constant fusion weight
- `no_uncertainty_gate`: keeps belief inference but uses a fixed observed/belief mixture instead of uncertainty-gated fusion
- `shuffled_uncertainty`: permutes uncertainty across the batch before computing the gate
- `no_intent`: removes latent intent inference and belief-conditioned control
- `no_active_query`: removes uncertainty-weighted probing
- `no_belief_kl`: removes posterior regularization for belief learning
- `no_intent_transition`: removes temporal consistency over latent intent
- `no_feasibility`: removes budget-aware / constraint-aware control
- `static_pref`: replaces drifting preferences with episode-static preferences
- `no_pcgrad`, `no_per`: optimization stabilizer ablations, report separately from the core novelty table when space is limited

Recommended reporting metrics:

- `HV`
- `UT`
- `ED`
- `violation_rate`
- `feasible_HV`
