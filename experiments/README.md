# Experiment Runners

This directory now contains grouped benchmark runners instead of the old
`run_paper_*` wrappers.

## Scripts

- `run_locomotion.sh`
  Runs the MuJoCo-style locomotion suite.
  Shared paper benchmarks keep the comparison:
  `becon`, `cola`, `q_pensieve`, `cmorl`, `gpi_ls`.
  The default paper preset is now aligned with the belief story:
  drifting preferences, a non-zero budget / action-cost constraint, and a
  minimal belief-centric BECON launch configuration.
  The current grouped preset also includes `MO-Walker2d-3d`,
  `MO-Swimmer-2d`, and `MO-Humanoid-2d`.

- `run_discrete.sh`
  Runs the discrete-action MORL suite through shared continuous-action proxy
  registrations:
  `Minecart`, `MO-Lunar-Lander-4d`, `Fruit-Tree`, and `MO-SuperMarioBros`.
  The script iterates the full algorithm set:
  `becon`, `cola`, `q_pensieve`, `cmorl`, `gpi_ls`.
  This runner requires the `Box2D` Python package for the shared Lunar Lander
  proxy. Minecart, Fruit-Tree, and Super Mario use continuous-action proxies so
  all algorithms can consume the same Box action-space interface.

- `run_building.sh`
  Iterates the same full algorithm set on `Building-9d`.
  This runner requires the `pvlib` Python package because the building
  benchmark is derived from the C-MORL building energy environment.

- `run_gpils_all.sh`
  Runs only the standalone `gpi_ls` baseline on the grouped benchmark suites:
  `locomotion`, `discrete`, and `building`.

- `run_becon_ablation.sh`
  Runs BECON ablations over the main locomotion paper suite.
  The default ablations now target the core paper hypothesis:
  `belief_feasible`, `observed_only`, `no_history_belief`,
  and `no_feasibility`.

- `run_arch_ablation.sh`
  Runs belief-encoder architecture ablations for `BECON` across the selected
  benchmark suites. The default encoder set is:
  `gru`, `mlp`, `tcn`, `transformer`.
  The runner is scoped to the main `belief_feasible` configuration and can be
  expanded or narrowed via `BELIEF_ENCODERS`, `BASE_VARIANT`, and
  `ABLATION_SUITES`.

- `run_selected_benchmark.sh`
  Runs the selected algorithm comparison only on:
  `MO-HalfCheetah-2d`, `MO-Walker2d-3d`, `MO-LunarLander-4d`, `MO-Ant-5d`.

- `run_selected_ablation.sh`
  Runs the core BECON ablations only on:
  `MO-HalfCheetah-2d`, `MO-Walker2d-3d`, `MO-LunarLander-4d`, `MO-Ant-5d`.

- `run_selected_arch_ablation.sh`
  Runs the belief-encoder architecture study only on:
  `MO-HalfCheetah-2d`, `MO-Walker2d-3d`, `MO-LunarLander-4d`, `MO-Ant-5d`.

- `run_selected_sensitivity_history_length.sh`
  Runs only the `history_length` sensitivity study on:
  `MO-HalfCheetah-2d`, `MO-HalfCheetah-5d`, `MO-Ant-4d`.

- `run_selected_sensitivity_intent_mix.sh`
  Runs only the `intent_mix` sensitivity study on:
  `MO-HalfCheetah-2d`, `MO-HalfCheetah-5d`, `MO-Ant-4d`.

- `run_selected_sensitivity_preference_drift.sh`
  Runs only the `preference_drift` sensitivity study on:
  `MO-HalfCheetah-2d`, `MO-HalfCheetah-5d`, `MO-Ant-4d`.

- `run_selected_sensitivity.sh`
  Runs the three selected sensitivity studies above on:
  `MO-HalfCheetah-2d`, `MO-HalfCheetah-5d`, `MO-Ant-4d`.

- `run_hidden_intent_inference.sh`
  Runs a BECON-only stress test for hidden intent inference on:
  `MO-HalfCheetah-2d`, `MO-Ant-4d`, `MO-HalfCheetah-5d`.
  The latent preference and budget remain clean, while the observed preference
  is noisy and the observed budget is delayed. It compares the full
  `belief_feasible` model against `observed_only`, `no_history_belief`, and
  `no_feasibility`, then writes `hidden_intent_summary.*` under the result root.

- `run_drift_comparison.sh`
  Runs the drift comparison suite on:
  `MO-HalfCheetah-2d`, `MO-Ant-3d`, `MO-Ant-4d`, and
  `MO-HalfCheetah-5d`. BECON is launched with the hidden-intent/drift setting,
  while the shared baseline runners are executed from the same script for a
  single result tree. The shared drift-story evaluator is enabled for COLA,
  Q-Pensieve, and GPI-LS; C-MORL keeps the standardized static comparison
  metrics. The script writes `drift_comparison_summary.*` under the result root.

- `run_building_drift_comparison.sh`
  Runs the same drift comparison protocol on the building benchmark
  `Building-9d`. It keeps the building-specific BECON defaults from
  `run_building.sh` (`history_length=4`, `eval_preferences=32`) while enabling
  the shared drift-story evaluator for COLA, Q-Pensieve, and GPI-LS. C-MORL
  keeps the standardized static comparison metrics. The script writes
  `building_drift_comparison_summary.*` under the result root.

- `eval_locomotion_checkpoints_drift.sh`
  Runs drift-story evaluation only, without training, by loading checkpoints
  produced by `run_locomotion.sh`. The default algorithms are `cola`,
  `q_pensieve`, and `gpi_ls`; C-MORL is skipped because offline drift trajectory
  evaluation is not wired for its archive outputs. The default source root is
  `main_results/comparison_runs/main/locomotion` when available, otherwise
  `comparison_runs/locomotion`.

- `run_all.sh`
  Master runner that executes selected groups in sequence.

- `common.sh`
  Shared bash helpers used by the runners above.

## Defaults

Group scripts accept overrides through environment variables.
Common ones are:

- `SEEDS`
- `TOTAL_STEPS`
- `EVAL_INTERVAL`
- `SAVE_INTERVAL`
- `EVAL_EPISODES`
- `DEVICE`
- `BUDGET`
- `ACTION_COST_COEF`
- `ALGORITHMS`
- `ENV_IDS`
- `RESULT_ROOT`
- `RESULTS_BASE`
- `BELIEF_ENCODERS`
- `BASE_VARIANT`
- `ABLATION_SUITES`

Default output roots:

- `comparison_runs/locomotion`
- `comparison_runs/discrete`
- `comparison_runs/building`
- `comparison_runs/ablation/becon`
- `comparison_runs/ablation/becon_arch`
- `comparison_runs/selected_benchmark`
- `comparison_runs/selected_ablation`
- `comparison_runs/selected_arch_ablation`
- `comparison_runs/hidden_intent_inference`
- `comparison_runs/drift_comparison`
- `comparison_runs/building_drift_comparison`
- `comparison_runs/drift_eval_from_locomotion`
- `comparison_runs/selected_sensitivity`

## Examples

Run the shared locomotion benchmark on CPU:

```bash
bash experiments/run_locomotion.sh
```

Run only two algorithms on three seeds:

```bash
ALGORITHMS="becon cola gpi_ls" SEEDS="1 2 3" bash experiments/run_locomotion.sh
```

Run only one environment:

```bash
ENV_IDS="MO-HalfCheetah-5d" bash experiments/run_locomotion.sh
```

Run all grouped suites:

```bash
bash experiments/run_all.sh
```

Run only GPI-LS on all grouped benchmark suites:

```bash
bash experiments/run_gpils_all.sh
```

Run only selected groups:

```bash
RUN_GROUPS="locomotion ablation" bash experiments/run_all.sh
```

Run the default core belief ablations:

```bash
bash experiments/run_becon_ablation.sh
```

Run the encoder ablation across all grouped suites:

```bash
bash experiments/run_arch_ablation.sh
```

Run only the architecture study on the locomotion presets:

```bash
bash experiments/run_arch_ablation.sh
```

Run only `gru` vs `transformer` on one environment:

```bash
ENV_IDS="MO-HalfCheetah-5d" BELIEF_ENCODERS="gru transformer" bash experiments/run_arch_ablation.sh
```

Run the selected 4-environment benchmark bundle:

```bash
bash experiments/run_selected_benchmark.sh
```

Run the selected 4-environment core ablations:

```bash
bash experiments/run_selected_ablation.sh
```

Run the selected 4-environment architecture study:

```bash
bash experiments/run_selected_arch_ablation.sh
```

Run all selected sensitivity studies:

```bash
bash experiments/run_selected_sensitivity.sh
```

Run the 4-environment drift comparison:

```bash
bash experiments/run_drift_comparison.sh
```

Run the building drift comparison:

```bash
bash experiments/run_building_drift_comparison.sh
```

Evaluate already trained locomotion checkpoints on the drift story setting:

```bash
bash experiments/eval_locomotion_checkpoints_drift.sh
```

Run only the history-length sensitivity study:

```bash
bash experiments/run_selected_sensitivity_history_length.sh
```

Run only the intent-mix sensitivity study:

```bash
bash experiments/run_selected_sensitivity_intent_mix.sh
```

Run only the preference-drift sensitivity study:

```bash
bash experiments/run_selected_sensitivity_preference_drift.sh
```

Include the support-stability ablation as well:

```bash
VARIANTS="belief_feasible observed_only no_history_belief no_feasibility static_value_support" bash experiments/run_becon_ablation.sh
```

## Notes

- `Q-Pensieve` requires `gymnasium` in the current code path.
- Many MuJoCo environments require the legacy `mujoco_py` stack used by this repo.
- `run_building.sh` depends on the additional building environment requirements
  used by `C-MORL`, such as `pvlib`.
- `run_discrete.sh` depends on `Box2D` for `MO-Lunar-Lander-4d`.
- `gpi_ls` depends on the standalone `GPI_LS/requirements.txt` packages,
  especially `cvxpy` and `pycddlib` for Linear Support.
- The BECON experiment helpers intentionally disable auxiliary pieces such as
  active querying, intent transition loss, contrastive loss, and curriculum by
  default so the paper preset stays centered on the history-conditioned belief
  and feasibility story.
- All grouped experiment runners now default to a constrained comparison preset
  with `BUDGET=0.01`. For environments without a native cost signal, the
  default `ACTION_COST_COEF=0.01` provides the proxy constraint used by the
  comparison exporters.
