# Experiment Inventory

This file records the experiment suites that already exist in the repository,
what each suite is intended to show, and the exact default configuration used
by the corresponding runner. The numeric result tables start after this
inventory.

## Common Settings

Unless a runner overrides them, shared defaults come from `experiments/common.sh`.

| Field | Default / meaning |
| --- | --- |
| Algorithms | `becon`, `cola`, `q_pensieve`, `cmorl`, `gpi_ls` |
| Seeds | `SEEDS=1` by default in scripts; main locomotion artifacts currently contain `seed1`, `seed2`, `seed3` for most datasets |
| Budget constraint | `BUDGET=0.01` |
| Fallback action cost | `ACTION_COST_COEF=0.01` |
| Eval episodes | `EVAL_EPISODES=3` |
| Eval interval | Usually `50000` steps |
| Save interval | Usually `50000` steps |
| Main metrics | `hv`, `ut`, `ed`, `front_size`, `mean_cost`, `violation_rate`, `feasible_hv`, `feasible_ut`, `feasible_front_size` |
| Drift/story metrics | `story_full_scalarized_return_per_step`, `story_full_post_change_utility`, `story_history_gain`, `story_full_violation_rate`, `story_full_mean_cost`, preference/budget inference errors |

Metric interpretation:

- `hv`: hypervolume of the Pareto front.
- `ut`: mean best scalarized utility over the evaluation preference grid.
- `ed`: pairwise diversity / spread of nondominated points.
- `mean_cost`: mean constraint cost.
- `violation_rate`: fraction of evaluated policies/steps whose cost exceeds the budget.
- `feasible_hv`, `feasible_ut`: `hv` and `ut` after filtering points with `mean_cost <= budget`.
- `story_full_post_change_utility`: utility immediately after preference/budget changes in drift evaluation.
- `story_history_gain`: improvement from using history/belief over observed-only control.

## Existing Experiment Suites

| Suite | Runner / notebook | Current result path | Purpose |
| --- | --- | --- | --- |
| Main locomotion comparison | `experiments/run_locomotion.sh`, `main_locomotion_result.ipynb` | `main_results/comparison_runs/main/locomotion`, `main_locomotion_result.csv` | Compare BeCon against COLA, Q-Pensieve, C-MORL, GPI-LS on continuous locomotion and Building-9d-style main results. |
| Main discrete comparison | `experiments/run_discrete.sh`, `main_result.ipynb` | `main_results/comparison_runs/main/discrete` | Compare algorithms on discrete/classic proxy tasks. |
| Building-9d comparison | `experiments/run_building.sh` | `main_results/comparison_runs/main/locomotion/Building-9d` and/or `main_results/comparison_runs/main/building` | Stress test high-dimensional objective control with 9 objectives. |
| Drift comparison, train under drift | `experiments/run_drift_comparison.sh` | `comparison_runs/drift_comparison` if default, or chosen `RESULT_ROOT` | Show performance when preference and budget are nonstationary during training/eval. |
| Drift comparison, eval pretrained checkpoints | `experiments/eval_locomotion_checkpoints_drift.sh`, `drift_comparison_result.ipynb` | `main_results/drift_comparison`, `drift_comparison_result.csv` | Reuse already trained locomotion checkpoints and evaluate them under the same drift story setting. |
| Building drift comparison | `experiments/run_building_drift_comparison.sh` | `comparison_runs/building_drift_comparison` if default | Same drift protocol as locomotion but for Building-9d. |
| BeCon component ablation | `experiments/run_becon_ablation.sh`, `ablation_becon_result.ipynb` | `main_results/comparison_runs/ablation/becon`, `ablation_becon_result.csv` | Test importance of belief/history and feasibility modules. |
| Selected sensitivity | `experiments/run_selected_sensitivity_*.sh`, `selected_sensitivity_result.ipynb` | `main_results/comparison_runs/ablation/selected_sensitivity`, `selected_sensitivity_result.csv` | Sweep key BeCon hyperparameters: history length, intent mix, preference drift. |
| Architecture ablation | `experiments/run_arch_ablation.sh`, `ablation_arch_loco_result.ipynb` | `main_results/comparison_runs/ablation/arch_loco`, `ablation_arch_loco_result.csv` | Compare belief encoder choices: GRU, MLP, TCN, Transformer. |
| Hidden intent inference | `experiments/run_hidden_intent_inference.sh` | `comparison_runs/hidden_intent_inference` if default | Stress test latent preference/budget inference under noisy observed preference and delayed budget. |
| Context-dependent dual ablation | `experiments/run_context_dual_ablation_drift.sh` | `main_results/comparison_runs/ablation/context_dual_drift` | Validate the context-dependent Lagrange multiplier against simpler dual variants. |
| Eval-only budget sweep | `experiments/eval_budget_sweep.sh` | `main_results/comparison_runs/ablation/budget_sweep` | Re-evaluate trained BeCon/COLA checkpoints with budgets `0.005`, `0.01`, `0.02` without retraining. |
| Discrete BeCon improvement | `experiments/run_discrete_becon_improvement.sh` | `comparison_runs/discrete_becon_improvement` if default | Test BeCon variants designed to improve poor discrete-task performance. |
| Plotting / visualization | `plot_locomotion_hv_convergence.ipynb`, `plot_pareto_points.ipynb` | `hv_convergence_*.csv/png`, `pareto_points_*_nd.csv/png` | Draw convergence curves and 2D/3D Pareto point plots for paper figures. |

## Main Locomotion Comparison

Runner: `experiments/run_locomotion.sh`

Meaning: this is the primary algorithm comparison on continuous-control MORL
tasks. It evaluates whether BeCon improves feasible Pareto quality under the
same budget and action-cost setting used for all algorithms.

Default configuration:

| Field | Value |
| --- | --- |
| Algorithms | `becon cola q_pensieve cmorl gpi_ls` |
| Datasets | `MO-Hopper-2d`, `MO-HalfCheetah-2d`, `MO-HalfCheetah-5d`, `MO-Ant-2d`, `MO-Ant-3d`, `MO-Ant-4d`, `MO-Ant-5d`, `MO-Walker2d-3d`, `MO-Swimmer-2d`, `MO-Humanoid` |
| Steps | `TOTAL_STEPS=500000` by script default; current main artifacts contain longer runs for several algorithms/datasets |
| Eval/save | `EVAL_INTERVAL=50000`, `SAVE_INTERVAL=50000` |
| Constraint | `BUDGET=0.01`, `ACTION_COST_COEF=0.01` |
| Result root | default `comparison_runs/locomotion`; paper artifacts are under `main_results/comparison_runs/main/locomotion` |
| Summary files | `main_locomotion_result.csv`, `main_locomotion_runs.csv`, `main_locomotion_overall.csv`, `main_locomotion_best.csv` |

Recommended paper metrics: `feasible_hv`, `feasible_ut`, `mean_cost`,
`violation_rate`. Secondary metrics: `hv`, `ut`, `ed`, `front_size`.

## Building-9d Main Comparison

Runner: `experiments/run_building.sh`

Meaning: tests scalability to a high-dimensional objective vector. This is
important because COLA-style dense preference grids are only practical for low
objective dimensions, while BeCon uses a smaller generic preference grid for
Building-9d.

Default configuration:

| Field | Value |
| --- | --- |
| Dataset | `Building-9d` / `building_9d` |
| Reward dimension | `9` |
| Algorithms | `becon cola q_pensieve cmorl gpi_ls` |
| Steps | `TOTAL_STEPS=1000000` |
| BeCon eval grid | `BECON_EVAL_PREFERENCE_SCHEME=becon`, `BECON_EVAL_PREFERENCES=32` |
| BeCon history length | `BECON_HISTORY_LENGTH=4` |
| Dependency | `pvlib` |
| Result root | default `comparison_runs/building`; current main table uses `main_results/comparison_runs/main/locomotion/Building-9d` |

## Main Discrete Comparison

Runner: `experiments/run_discrete.sh`

Meaning: checks whether the algorithms transfer to discrete/classic proxy
domains, where BeCon was observed to be weaker and therefore needs separate
analysis.

Default configuration:

| Field | Value |
| --- | --- |
| Datasets | `Minecart`, `Fruit-Tree`, `MO-SuperMarioBros`, `MO-Lunar-Lander-4d` |
| Reward dims | `3`, `6`, `5`, `4` |
| Steps | `TOTAL_STEPS=1000000` |
| Eval/save | `50000` |
| Episode cap | `DISCRETE_MAX_EPISODE_STEPS=500` |
| Dependency | `Box2D` for Lunar Lander |
| Result root | default `comparison_runs/discrete`; current artifacts under `main_results/comparison_runs/main/discrete` |

## Drift Comparison

Runner for training under drift: `experiments/run_drift_comparison.sh`

Meaning: demonstrates robustness when preferences and budgets change over time.
This is a direct match to the hidden-intent/nonstationary setting that BeCon is
designed for.

Default configuration:

| Field | Value |
| --- | --- |
| Datasets | `MO-HalfCheetah-2d`, `MO-Ant-3d`, `MO-Ant-4d`, `MO-HalfCheetah-5d` |
| Algorithms | `becon cola q_pensieve cmorl gpi_ls` |
| BeCon variant | `belief_feasible` |
| Steps | `TOTAL_STEPS=300000` |
| Preference mode | `drift` |
| Preference refresh | `50` steps |
| Preference drift | `0.25` |
| Observed preference noise | `0.15` |
| Dynamic budget | enabled |
| Budget range | `[0.005, 0.020]` |
| Budget refresh | `50` steps |
| Budget drift | `0.30` |
| Budget observation delay | `20` steps |
| Story eval episodes | `5` |
| Adaptation window | `20` |

Runner for evaluating pretrained checkpoints under drift:
`experiments/eval_locomotion_checkpoints_drift.sh`

This script avoids retraining baselines. It loads checkpoints from
`main_results/comparison_runs/main/locomotion`, evaluates them with the same
drift story protocol, and writes results to `main_results/drift_comparison`.
Default behavior is `ALGORITHMS="cola q_pensieve gpi_ls"`,
`EVAL_CHECKPOINT_STEPS=latest`, `SEEDS=1`, and `SKIP_ENV_IDS=MO-Ant-2d`.

Main drift metrics:

- `story_full_scalarized_return_per_step`: average drift-story utility.
- `story_full_post_change_utility`: adaptation quality after preference/budget changes.
- `story_history_gain`: utility gain from history/belief versus observed-only.
- `story_full_violation_rate`, `story_full_mean_cost`: constraint robustness during drift.
- `story_full_observed_pref_l1`, `story_full_observed_budget_mae`: observation noise/delay error.

## BeCon Component Ablation

Runner: `experiments/run_becon_ablation.sh`

Meaning: isolates the contribution of BeCon modules.

Variants:

| Variant | Meaning |
| --- | --- |
| `belief_feasible` | Full BeCon setting used as the main ablation baseline |
| `observed_only` | Removes belief fusion by setting intent mix to observed-only |
| `no_history_belief` | Removes history-conditioned belief/intent inference |
| `no_feasibility` | Disables budget-aware feasibility/constraint control |

Default configuration:

| Field | Value |
| --- | --- |
| Datasets | `MO-Hopper-2d`, `MO-Hopper-3d`, `MO-Hopper-5d`, `MO-HalfCheetah-2d`, `MO-HalfCheetah-5d`, `MO-Ant-2d`, `MO-Ant-3d`, `MO-Ant-4d`, `MO-Ant-5d` |
| Steps | `TOTAL_STEPS=100000` |
| Eval/save | `20000` |
| Result root | `main_results/comparison_runs/ablation/becon` for current CSV |
| Summary files | `ablation_becon_result.csv`, `ablation_becon_runs.csv`, `ablation_becon_overall.csv` |

## Selected Sensitivity

Runners:

- `experiments/run_selected_sensitivity_history_length.sh`
- `experiments/run_selected_sensitivity_intent_mix.sh`
- `experiments/run_selected_sensitivity_preference_drift.sh`

Meaning: tests whether BeCon is sensitive to core hyperparameters.

Shared default configuration:

| Field | Value |
| --- | --- |
| Datasets | `MO-HalfCheetah-2d`, `MO-HalfCheetah-5d`, `MO-Ant-4d` |
| BeCon variant | `belief_feasible` |
| Steps | `300000` |
| Eval/save | `50000` |
| Eval episodes | `3` |
| Result root | `main_results/comparison_runs/ablation/selected_sensitivity` |

Sweeps:

| Study | Values | Meaning |
| --- | --- | --- |
| `history_length` | `0 2 4 8 16` | How much interaction history is needed for hidden context inference |
| `intent_mix` | `0.0 0.25 0.5 0.75 1.0` | Balance between observed preference and inferred belief/context |
| `preference_drift` | `0.05 0.1 0.2 0.4` | Robustness to different preference drift magnitudes |

## Architecture Ablation

Runner: `experiments/run_arch_ablation.sh`

Meaning: evaluates whether the history encoder design matters.

Default configuration:

| Field | Value |
| --- | --- |
| Datasets | `MO-HalfCheetah-2d`, `MO-Walker2d-3d`, `MO-Ant-4d`, `MO-Ant-5d` |
| Encoders | `gru`, `mlp`, `tcn`, `transformer` |
| Base variant | `belief_feasible` |
| Steps | `500000` |
| Eval/save | `50000` |
| Result root | `main_results/comparison_runs/ablation/arch_loco` for current CSV |
| Summary files | `ablation_arch_loco_result.csv`, `ablation_arch_loco_runs.csv`, `ablation_arch_loco_overall.csv` |

## Hidden Intent Inference

Runner: `experiments/run_hidden_intent_inference.sh`

Meaning: focuses on the hidden-intent story. Latent preference and budget are
clean internally, but the controller sees noisy preferences and delayed budget
observations. This experiment supports claims about belief inference.

Default configuration:

| Field | Value |
| --- | --- |
| Datasets | `MO-HalfCheetah-2d`, `MO-Ant-4d`, `MO-HalfCheetah-5d` |
| Variants | `belief_feasible`, `observed_only`, `no_history_belief`, `no_feasibility` |
| Steps | `300000` |
| Drift/noise | Preference drift `0.25`, preference obs noise `0.15` |
| Budget drift | range `[0.005, 0.020]`, drift `0.30`, delay `20` |
| Main summary metrics | preference L1 errors, budget MAE, `story_history_gain`, cost/violation deltas |

## Context-Dependent Dual Ablation

Runner: `experiments/run_context_dual_ablation_drift.sh`

Meaning: validates the claim that BeCon benefits from a context-dependent dual
variable rather than a single global Lagrange multiplier.

Variants:

| Variant | Dual form |
| --- | --- |
| `full` | `lambda_psi(B_tilde, z_t)` |
| `global_dual` | one global learned multiplier |
| `budget_only_dual` | `lambda_psi(B_tilde)` |
| `belief_only_dual` | `lambda_psi(z_t)` |
| `fixed_penalty` | fixed non-learned penalty |

Default configuration:

| Field | Value |
| --- | --- |
| Datasets | `MO-Ant-2d`, `MO-HalfCheetah-2d` |
| Steps | `300000` |
| Drift setting | same as `run_drift_comparison.sh` |
| Fixed penalty | `BECON_FIXED_DUAL_PENALTY=1.0` |
| Result root | `main_results/comparison_runs/ablation/context_dual_drift` |

## Eval-Only Budget Sweep

Runner: `experiments/eval_budget_sweep.sh`

Meaning: tests whether the final Pareto set remains feasible when the evaluation
budget threshold changes. This is cheap because it does not retrain models.

Default configuration:

| Field | Value |
| --- | --- |
| Source checkpoints | `main_results/comparison_runs/main/locomotion` |
| Algorithms | `becon`, `cola` |
| Seeds | `seed1` |
| Checkpoint | latest checkpoint only |
| Budgets | `0.005`, `0.01`, `0.02` |
| Drift story | disabled, eval-only |
| Result root | `main_results/comparison_runs/ablation/budget_sweep` |
| Summary metrics | `budget`, `mean_cost`, `violation_rate`, `feasible_hv`, `feasible_ut`, `feasible_front_size`, `hv`, `ut`, `ed`, `front_size` |

## Discrete BeCon Improvement

Runner: `experiments/run_discrete_becon_improvement.sh`

Meaning: targeted follow-up for weak BeCon results on discrete tasks. It tests
whether removing cost/feasibility pressure, simplifying the policy setting, or
using discrete-specific update settings improves BeCon.

Default configuration:

| Field | Value |
| --- | --- |
| Datasets | `Minecart`, `MO-LunarLander-4d` |
| Variants | `becon`, `discrete_no_cost`, `discrete_plain`, `discrete_curriculum`, `discrete_updates2_low_entropy` |
| Steps | `500000` |
| Eval/save | `50000` |
| Cost setting | most discrete variants use `BUDGET=0.0`, `ACTION_COST_COEF=0.0` |

## Visualization / Paper Figure Scripts

| Notebook | Output | Meaning |
| --- | --- | --- |
| `plot_locomotion_hv_convergence.ipynb` | `hv_convergence_<dataset>.csv/png` | HV convergence over 50k-step bins, with mean/std over seeds |
| `plot_pareto_points.ipynb` | `pareto_points_MO-Ant-2d_nd.csv`, `pareto_points_MO-Ant-3d_nd.csv` | 2D and 3D Pareto point visualizations for five algorithms |
| `main_locomotion_result.ipynb` | `main_locomotion_result.csv` | Main algorithm comparison summary |
| `selected_sensitivity_result.ipynb` | `selected_sensitivity_result.csv` | Selected sensitivity aggregation |
| `ablation_becon_result.ipynb` | `ablation_becon_result.csv` | BeCon component ablation aggregation |
| `ablation_arch_loco_result.ipynb` | `ablation_arch_loco_result.csv` | Architecture ablation aggregation |
| `drift_comparison_result.ipynb` | `drift_comparison_result.csv` | Drift comparison aggregation |

## Current Gaps / Not Yet Fully Covered

- Uncertainty-gate ablation is not yet an independent table. Existing proxies
  are `observed_only`, `no_history_belief`, and hidden-intent metrics, but a
  direct gate-on/gate-off ablation would be cleaner for the paper.
- Budget sweep is implemented as an eval-only script, but full train-time
  budget-range sensitivity is not yet a separate completed suite.
- Context-dependent dual ablation now has a runner, but the final result table
  should be generated after running `experiments/run_context_dual_ablation_drift.sh`.