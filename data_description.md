# Dataset, Preference, and Budget Description

This file describes the datasets used in `result_experiments.md`, plus the
preference and budget mechanism used to produce the feasible metrics.

Primary code sources:

- Experiment runners: `experiments/run_locomotion.sh`,
  `experiments/run_building.sh`, `experiments/common.sh`
- Environment registry: `BECON/environments/__init__.py`
- Locomotion environments: `BECON/environments/*.py`
- Building environment proxy: `comparison/building_envs.py`,
  `C-MORL/environments/building/env_building.py`
- Preference, budget, and replay data path: `BECON/data.py`,
  `BECON/trainer.py`, `BECON/metrics.py`

All reward formulas below are per-step objective rewards. The reported
evaluation metrics use episode returns, i.e. the sum of these vectors over one
episode.

## Common Setup

Each environment returns a multi-objective reward vector

```text
r_t = [R_1(s_t, a_t), ..., R_K(s_t, a_t)]
```

where `K` is the number of objectives. A user preference is a simplex vector

```text
w_t in Delta^{K-1}, w_i >= 0, sum_i w_i = 1
```

and scalarized utility is

```text
u_t = w_t^T r_t
U(tau, w) = w^T sum_t r_t
```

BECON conditions the policy on the current preference, the budget, and a
history window. The transition history feature is

```text
h_t = [s_t, normalized_action_t, r_t, w_t, c_t, B_t]
```

The default history length is `H = 8` for locomotion. Building-9d uses
`H = 4`. The sensitivity experiments sweep `H in {0, 2, 4, 8, 16}`.

## Preferences

Training preferences are sampled online:

- Default case: `w ~ Dirichlet(1_K)`.
- `MO-Ant-5d`: hierarchical sampling is used. First sample a 2-way split
  between speed and the four energy objectives, then sample a 4-way split
  inside the energy group.

The default BECON preference process in the experiment scripts is preference
drift:

```text
preference_mode = drift
preference_refresh_steps = 50
preference_drift = 0.2
w_new = normalize((1 - rho) * w_old + rho * w_sampled)
```

where `rho = preference_drift`. The selected sensitivity study changes
`rho in {0.05, 0.1, 0.2, 0.4}`.

Evaluation preferences:

- For `K = 2..6`, the default scheme is `cola_preference_grid(K)`.
- Grid levels are `{2: 200, 3: 20, 4: 10, 5: 5, 6: 4}`.
- This gives 201 preferences for 2d, 231 for 3d, 286 for 4d, and 126 for 5d.
- Building-9d uses the BECON evaluation grid with 32 preferences because the
  COLA grid is only defined for 2 to 6 objectives.

## Budget And Feasibility

The budget is not added as an objective in `r_t`. It is an external constraint
channel used for training, replay, history conditioning, and feasible metrics.

Default values in the experiment runners:

```text
BUDGET = 0.01
ACTION_COST_COEF = 0.01
```

The constraint extractor uses this priority:

1. If `info` contains `constraint`, `cost`, or `violation`, use that value.
2. If `constraint_indices` are configured, use the negative reward values at
   those indices as proxy violations.
3. Otherwise, use action-cost fallback:

```text
c_t = alpha_c * mean_i(a_{t,i}^2)
alpha_c = ACTION_COST_COEF = 0.01
```

The experiments in `result_experiments.md` use the action-cost fallback. The
mean episode cost is

```text
C(tau) = (1 / T) * sum_t c_t
```

An evaluated trajectory is feasible when

```text
C(tau) <= B, where B = 0.01
```

`Feasible HV`, `Feasible UT`, and `Feasible front` are computed from the
non-dominated points that satisfy this budget. `Mean cost` is the average of
`C(tau)` over evaluation preferences and episodes.

BECON also supports dynamic budgets, where a sampled budget can drift during
rollout, but the main results here use the fixed budget above.

## Result Data Layout

`result_experiments.md` is organized from these result directories:

- Main comparison: `main_results/comparison_runs/main`
- Selected sensitivity: `main_results/comparison_runs/ablation/selected_sensitivity`
- BECON component ablation: `main_results/comparison_runs/ablation/becon`
- Architecture ablation: `main_results/comparison_runs/ablation/arch_loco`

The main comparison uses seed 1 and compares:

```text
BECON, COLA, Q-Pensieve, C-MORL
```

The selected sensitivity study uses BECON on:

```text
MO-HalfCheetah-2d, MO-Ant-4d, MO-HalfCheetah-5d
```

and sweeps:

```text
history_length in {0, 2, 4, 8, 16}
intent_mix in {0.0, 0.25, 0.5, 0.75, 1.0}
preference_drift in {0.05, 0.1, 0.2, 0.4}
```

The BECON component ablation variants are:

- `belief_feasible`: full/default BECON configuration.
- `no_uncertainty_gate`: keeps the belief inference path and the same
  `intent_mix`, but replaces uncertainty-gated fusion with a fixed mixture.
- `recurrent_concat`: removes task decoding and fusion; the policy receives
  the history belief state together with the observed preference/budget.
- `fixed_alpha_fusion`: removes uncertainty dependence from the fusion weight;
  the observed and belief-derived descriptors are mixed with constant alpha.
- `shuffled_uncertainty`: keeps the gate formula but permutes uncertainty
  across each training batch to disrupt uncertainty calibration.
- `observed_only`: sets `intent_mix = 0.0`; the policy uses the observed
  preference/budget path without fusing inferred intent.
- `no_history_belief`: disables the intent/belief path and sets
  `intent_mix = 0.0`.
- `no_feasibility`: disables budget-aware feasibility control and removes the
  budget-utilization penalty.

The architecture ablation changes only the belief encoder:

```text
mlp, gru, tcn, transformer
```

## Dataset Summary

| Dataset | Env id used by BECON | K | State dim | Action dim | Horizon | Eval preferences | Budget |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| MO-Ant-2d | `MO-Ant-2d` | 2 | 27 | 8 | 500 | COLA 201 | 0.01 |
| MO-HalfCheetah-2d | `MO-HalfCheetah-2d` | 2 | 17 | 6 | 500 | COLA 201 | 0.01 |
| MO-Hopper-2d | `MO-Hopper-2d` | 2 | 11 | 3 | 500 | COLA 201 | 0.01 |
| MO-Humanoid | `MO-Humanoid-2d` | 2 | 376 | 17 | 1000 | COLA 201 | 0.01 |
| MO-Swimmer-2d | `MO-Swimmer-2d` | 2 | 8 | 2 | 500 | COLA 201 | 0.01 |
| MO-Ant-3d | `MO-Ant-3d` | 3 | 27 | 8 | 500 | COLA 231 | 0.01 |
| MO-Walker2d-3d | `MO-Walker2d-3d` | 3 | 17 | 6 | 500 | COLA 231 | 0.01 |
| MO-Ant-4d | `MO-Ant-4d` | 4 | 27 | 8 | 500 | COLA 286 | 0.01 |
| MO-Ant-5d | `MO-Ant-5d` | 5 | 27 | 8 | 500 | COLA 126 | 0.01 |
| MO-HalfCheetah-5d | `MO-HalfCheetah-5d` | 5 | 17 | 6 | 500 | COLA 126 | 0.01 |
| Building-9d | `building_9d` | 9 | 29 | 23 | 480 | BECON 32 | 0.01 |

## Dataset Details

Indexing for action groups follows the code. For grouped actions like
`a[0:2]`, the slice is Python-style: it includes indices 0 and 1.

### MO-HalfCheetah-2d

Observation and action spaces:

```text
S in R^17, A in R^6, T = 500, K = 2
```

Actions are clipped to `[-1, 1]`. Let `v_x = (x_after - x_before) / dt` and
`C_alive = 1`.

```text
R_1 = min(4, v_x) + C_alive
R_2 = 4 - sum_i a_i^2 + C_alive
```

`R_1` rewards forward speed. `R_2` rewards energy efficiency. Budget is added
outside the reward vector as `c_t = 0.01 * mean_i(a_i^2)` and feasibility uses
`C(tau) <= 0.01`.

### MO-HalfCheetah-5d

Observation and action spaces:

```text
S in R^17, A in R^6, T = 500, K = 5
```

Actions are clipped to `[-1, 1]`. Let `v_x = (x_after - x_before) / dt`,
`h` be body height, `h_0` be initial body height, and `C_alive = 1`.

```text
R_1 = 0.5 * v_x + C_alive
R_2 = 20 * (h - h_0) + C_alive
R_3 = 4 - 3 * mean(a[0]^2, a[3]^2) + C_alive
R_4 = 4 - 3 * mean(a[1]^2, a[2]^2) + C_alive
R_5 = 4 - 3 * mean(a[3]^2, a[4]^2) + C_alive
```

The objectives are forward speed, jump height, and three actuator-group energy
objectives. Budget uses the common action-cost constraint.

### MO-Ant-2d

Observation and action spaces:

```text
S in R^27, A in R^8, T = 500, K = 2
```

Actions are clipped to `[-1, 1]`. Let `v_x` and `v_y` be torso velocity in the
two horizontal axes. The shared alive/control term is

```text
R_other = 1 - 0.5 * sum_i a_i^2
```

Objectives:

```text
R_1 = v_x + R_other
R_2 = v_y + R_other
```

The objectives reward movement in the x and y directions while penalizing
large actions. Budget uses the common action-cost constraint.

### MO-Ant-3d

Observation and action spaces:

```text
S in R^27, A in R^8, T = 500, K = 3
```

Actions are clipped to `[-1, 1]`. Let `v_x` and `v_y` be horizontal torso
velocity.

```text
R_1 = v_x
R_2 = v_y
R_3 = 4 - 0.5 * sum_i a_i^2
```

The third objective is energy efficiency. Budget uses the common action-cost
constraint.

### MO-Ant-4d

Observation and action spaces:

```text
S in R^27, A in R^8, T = 500, K = 4
```

Actions are clipped to `[-1, 1]`. Let `v_x` be forward torso velocity. Each
objective combines forward progress with one pair of actuator-efficiency terms.

```text
R_1 = 4 - 4 * mean(a[0:2]^2) + v_x
R_2 = 4 - 4 * mean(a[2:4]^2) + v_x
R_3 = 4 - 4 * mean(a[4:6]^2) + v_x
R_4 = 4 - 4 * mean(a[6:8]^2) + v_x
```

Budget uses the common action-cost constraint.

### MO-Ant-5d

Observation and action spaces:

```text
S in R^27, A in R^8, T = 500, K = 5
```

Actions are clipped to `[-1, 1]`. Let `v_x` be forward torso velocity.

```text
R_1 = v_x
R_2 = 4 - 4 * mean(a[0:2]^2)
R_3 = 4 - 4 * mean(a[2:4]^2)
R_4 = 4 - 4 * mean(a[4:6]^2)
R_5 = 4 - 4 * mean(a[6:8]^2)
```

`R_1` is forward speed, and `R_2..R_5` are leg-pair energy objectives.
Training preferences use the special hierarchical sampler described above.
Budget uses the common action-cost constraint.

### MO-Hopper-2d

Observation and action spaces:

```text
S in R^11, A in R^3, T = 500, K = 2
```

Actions are clipped to `[-2, -2, -4] <= a <= [2, 2, 4]`. Let
`v_x = (x_after - x_before) / dt`, `h` be height, and `h_0` be initial height.

```text
R_other = 1 - 2e-4 * sum_i a_i^2
R_1 = 1.5 * v_x + R_other
R_2 = 12 * (h - h_0) + R_other
```

`R_1` rewards forward running. `R_2` rewards jump height. Budget uses
`c_t = 0.01 * mean_i(a_i^2)` on the environment-scale action, so Hopper can
consume more budget because its action bounds are larger than `[-1, 1]`.

### MO-Swimmer-2d

Observation and action spaces:

```text
S in R^8, A in R^2, T = 500, K = 2
```

Actions are clipped to `[-1, 1]`. Let `v_x = (x_after - x_before) / dt`.

```text
R_1 = v_x
R_2 = 0.3 - 0.15 * sum_i a_i^2
```

`R_1` rewards forward movement. `R_2` rewards energy efficiency. Budget uses
the common action-cost constraint.

### MO-Walker2d-3d

Observation and action spaces:

```text
S in R^17, A in R^6, T = 500, K = 3
```

Actions are clipped to `[-1, 1]`. Let `v_x = (x_after - x_before) / dt`,
`theta` be torso angle, and `C_alive = 1`.

```text
R_1 = v_x + C_alive
R_2 = 4 - sum_i a_i^2 + C_alive
R_3 = 2 - 3 * abs(theta) + C_alive
```

The objectives are speed, energy efficiency, and balance stability. Budget uses
the common action-cost constraint.

### MO-Humanoid

Observation and action spaces:

```text
S in R^376, A in R^17, T = 1000, K = 2
```

Let `v_x` be the humanoid mass-center velocity in the x direction and
`C_alive = 3`.

```text
R_1 = 1.25 * v_x + C_alive
R_2 = 3 - 4 * sum_i ctrl_i^2 + C_alive
```

`R_1` rewards forward running. `R_2` rewards energy efficiency. The episode
terminates when torso height leaves the interval `[1.0, 2.0]`. Budget uses the
common action-cost constraint.

### Building-9d

Environment setup:

```text
Building = OfficeLarge
Weather = Warm_Marine
Location = ElPaso
S in R^29, A in R^23, T = 480, K = 9
```

The 23 action dimensions are HVAC control values for building zones. The
observation contains 23 normalized zone temperatures plus outdoor temperature,
global horizontal irradiance, ground temperature, occupancy power, carbon
intensity, and electricity price.

The building zones are split into three groups:

```text
bottom: 9 zones
middle: 7 zones
top: 7 zones
```

Let `e = X_new * AC_map - target * AC_map` be temperature error, and let
`a_bottom`, `a_middle`, and `a_top` be the action slices for the three zone
groups. The target temperature is 20 degrees Celsius.

Comfort objectives:

```text
R_1 = (20 * 9 - ||e_bottom||_1) / 20
R_2 = (20 * 7 - ||e_middle||_1) / 20
R_3 = (20 * 7 - ||e_top||_1) / 20
```

Energy objectives:

```text
R_4 = (20 * 9 - ||a_bottom||_1) / 20
R_5 = (20 * 7 - ||a_middle||_1) / 20
R_6 = (20 * 7 - ||a_top||_1) / 20
```

Ramping objectives:

```text
R_7 = 9 - abs(||a_bottom^{t-1}||_1 - ||a_bottom^{t-2}||_1)
R_8 = 7 - abs(||a_middle^{t-1}||_1 - ||a_middle^{t-2}||_1)
R_9 = 7 - abs(||a_top^{t-1}||_1 - ||a_top^{t-2}||_1)
```

For the first two transitions, the ramping reward is `0` because there are not
enough previous actions. Budget uses the common action-cost constraint.

## Metric Definitions

The tables in `result_experiments.md` use these columns:

- `Feasible HV`: hypervolume of the feasible Pareto front. Reference point is
  zero for locomotion and building tasks.
- `Feasible UT`: average over evaluation preferences of
  `max_{R in feasible_front} w^T R`.
- `ED`: mean pairwise Euclidean distance between non-dominated points.
- `Mean cost`: average episode mean cost `C(tau)`.
- `Feasible front`: number of non-dominated feasible points.

Thus, the budget changes which points enter the feasible front, but it does not
change the environment reward vector itself.
