# BECON Parameters and Environment Settings

This file summarizes the implementation-level parameters of BECON and the environment settings used in the experiments. It is intended as a paper-writing reference. Source files: `BECON/main.py`, `BECON/trainer.py`, `BECON/models.py`, `BECON/data.py`, `experiments/common.sh`, `experiments/run_locomotion.sh`, `experiments/run_building.sh`, `experiments/run_discrete.sh`, and `experiments/run_drift_comparison.sh`.

## 1. BECON Model Architecture

| Component | Setting |
|---|---|
| Shared state encoder | MLP: `state_dim -> 256 -> 256 -> latent_dim`, ELU activations, LayerNorm output |
| Latent dimension | `latent_dim = 64` |
| Latent dynamics model | Gated residual MLP over `[latent, action]`: MLP delta plus sigmoid gate, LayerNorm output |
| Policy network | Gaussian tanh-squashed policy, MLP over `[latent, preference, budget, belief]` |
| Policy hidden layers | `(256, 256)`, ELU |
| Critic networks | Twin distributional critics `Q1`, `Q2`, each predicts `reward_dim x num_atoms` logits |
| Critic hidden layers | `(256, 256)`, ELU |
| Distributional value atoms | `num_atoms = 51` |
| Initial value support | `[-500, 500]` |
| Adaptive value support | Enabled in experiment scripts; margin `0.25` |
| Cost head | Distributional cost model over `[latent, action, preference, budget, belief]` |
| Cost atoms | `num_cost_atoms = 51` |
| Cost support | `[0, 1]` |
| CVaR level | `cvar_alpha = 0.9` |
| Belief encoder | GRU by default in experiments |
| Belief dimension | `intent_dim = 64` |
| Belief input per transition | `[state, action, reward vector, observed preference, constraint, observed budget]` |
| History length | `8` for locomotion and drift; `4` for Building-9d |
| Preference/budget decoder | MLPs from belief latent to inferred preference and inferred budget |
| Dual variable | Context-dependent Lagrange multiplier by default: `lambda(B, z) = softplus(MLP([B, z]))` |

Other supported dual ablations in code are `global`, `budget`, `belief`, and `fixed`.

## 2. Main Training Hyperparameters

These are the effective values used by the shared experiment launcher for BECON unless overridden by a specific script or shell variable.

| Parameter | Value | Meaning |
|---|---:|---|
| Optimizer | Adam | Used for main network, actor, and dual variable |
| Replay buffer size | `1,000,000` | Maximum transitions |
| Batch size | `256` | Mini-batch size |
| Random start steps | `10,000` | Initial exploration before updates |
| Updates per environment step | `1` | Gradient updates per collected step |
| Discount factor | `0.99` | Bellman discount |
| Target update rate | `0.005` | Soft target-network update coefficient |
| Actor learning rate | `3e-4` | Policy optimizer |
| Main learning rate | `3e-4` | Encoder, critics, belief, dynamics, cost head |
| Dual learning rate | `1e-4` | Lagrange optimizer default in `BECON/main.py` |
| Entropy coefficient | `0.2` | SAC-style entropy regularization |
| Latent dynamics coefficient | `1.0` | Weight on latent transition MSE |
| Contrastive coefficient | `0.0` in main runs; `0.1` in drift runs | Optional latent contrastive regularizer |
| Constraint loss coefficient | `0.5` | Weight on distributional cost CE in experiment launcher |
| Constraint warm-up | `10,000` steps | Linear ramp for constraint losses and dual update |
| Budget-utilization coefficient | `0.2` | Optional penalty for underusing budget |
| Budget-utilization target | `0.9` | Target fraction of budget |
| Dual mode | `context` | Lagrange depends on fused budget and belief |
| Fixed dual penalty | `1.0` | Used only in `fixed` dual ablation |
| Prioritized replay | Disabled by default | Code supports PER but launcher does not enable it |
| PCGrad | Disabled by default | Code supports PCGrad but launcher does not enable it |
| Curriculum preference sampling | `0.0` in main BECON runs | Code default is `0.3`, but launcher sets `0.0` |

Important implementation note: `TrainerConfig` defines some nonzero defaults, but `experiments/common.sh` overrides several of them for the main BECON variant. In particular, the main comparison launcher sets `contrastive_coef=0.0`, `active_query_coef=0.0`, `intent_transition_coef=0.0`, and `curriculum_prob=0.0`.

## 3. Belief, Drift, and Context Parameters

### Main comparison setting

| Parameter | Value |
|---|---:|
| Preference mode | `drift` |
| Preference refresh interval | `50` steps |
| Preference drift coefficient | `0.2` |
| Preference observation noise | `0.0` |
| Dynamic budget | Disabled |
| Base budget | `B = 0.01` |
| Budget refresh interval | `50` steps, relevant only when dynamic budget is enabled |
| Budget drift coefficient | `0.2`, relevant only when dynamic budget is enabled |
| Budget observation delay | `0` |
| Budget observation noise | `0.0` |
| Intent mix | `0.5` |
| Intent reconstruction coefficient | `1.0` |
| Belief KL coefficient | `0.001` |
| Active query coefficient | `0.0` |
| Intent transition coefficient | `0.0` |

The fused context is recomputed during each update from replayed history, observed preferences, and observed budgets. It is not stored as a fixed fused context in the replay buffer.

### Drift comparison setting

The drift-specific experiment in `experiments/run_drift_comparison.sh` uses a stronger hidden-context setting:

| Parameter | Value |
|---|---:|
| Total steps | `300,000` by script default |
| Preference mode | `drift` |
| Preference refresh interval | `50` steps |
| Preference drift coefficient | `0.25` |
| Preference observation noise | `0.15` |
| Dynamic budget | Enabled |
| Budget range | `[0.005, 0.020]` |
| Budget refresh interval | `50` steps |
| Budget drift coefficient | `0.30` |
| Budget observation delay | `20` steps |
| Budget observation noise | `0.0` |
| History length | `8` |
| Intent mix | `0.5` |
| Intent reconstruction coefficient | `1.0` |
| Intent transition coefficient | `0.5` |
| Belief KL coefficient | `0.001` |
| Active query coefficient | `0.1` |
| Contrastive coefficient | `0.1` |
| Story evaluation episodes | `5` |
| Story adaptation window | `20` steps |

## 4. Evaluation Parameters

| Parameter | Main value |
|---|---:|
| Evaluation interval | `50,000` environment steps |
| Save interval | `50,000` environment steps |
| Evaluation episodes per preference | `3` |
| Evaluation preferences, locomotion | `201` |
| Evaluation preference scheme, locomotion | `cola` grid |
| Evaluation preferences, Building-9d | `32` |
| Evaluation preference scheme, Building-9d | `becon` grid |
| Standard feasibility threshold | `B = 0.01` unless using budget sweep or drift dynamic budgets |
| Feasibility cost | Mean episode cost |
| Violation rule | Episode cost `> B` |
| HV reference point, locomotion/building | Zero vector of reward dimension |
| HV reference point, Minecart | `(-1, -1, -200)` |
| HV reference point, Fruit Tree | `(-1, -1, -1, -1, -1, -1)` |
| HV reference point, Super Mario | `(-100, -10, -100, -10, -10)` |
| HV reference point, Lunar Lander 4d | `(-T-1, -101, -T-1, -T-1)`, where `T` is the discrete episode cap |

For main paper tables, the result directory contains final checkpoints at `1,000,000` steps for the main comparison runs. The current `experiments/run_locomotion.sh` file has a local default of `500,000`; use the actual executed value when reporting final training budget.

## 5. Constraint and Budget Definition

The training/evaluation cost is extracted in the following priority order:

1. Use `info["constraint"]`, `info["cost"]`, or `info["violation"]` if the environment provides one.
2. If `constraint_indices` are configured, use the sum of positive violations from selected reward dimensions: `sum(max(-r_i, 0))`.
3. Otherwise, use the action-cost proxy:

```text
c_t = action_cost_coef * mean(a_t^2)
```

In the main benchmark scripts, `action_cost_coef = 0.01` and `B = 0.01`. In drift experiments, the hidden budget varies over `[0.005, 0.020]`, while the observed budget can be delayed/noisy before belief fusion.

## 6. Environment and Task Settings

### Locomotion and Building Tasks

| Display name | BECON env id | Reward dim | Observation dim | Action dim | Horizon | Objective summary |
|---|---|---:|---:|---:|---:|---|
| MO-Hopper-2d | `MO-Hopper-2d` | 2 | 11 | 3 | 500 | Running speed and jumping height |
| MO-HalfCheetah-2d | `MO-HalfCheetah-2d` | 2 | 17 | 6 | 500 | Running speed and energy efficiency |
| MO-HalfCheetah-5d | `MO-HalfCheetah-5d` | 5 | 17 | 6 | 500 | Forward speed, jump, and grouped energy objectives |
| MO-Ant-2d | `MO-Ant-2d` | 2 | 27 | 8 | 500 | x-axis and y-axis locomotion rewards |
| MO-Ant-3d | `MO-Ant-3d` | 3 | 27 | 8 | 500 | x velocity, y velocity, and energy objective |
| MO-Ant-4d | `MO-Ant-4d` | 4 | 27 | 8 | 500 | Four action-group energy/forward objectives |
| MO-Ant-5d | `MO-Ant-5d` | 5 | 27 | 8 | 500 | Forward velocity plus four action-group energy objectives |
| MO-Walker2d-3d | `MO-Walker2d-3d` | 3 | 17 | 6 | 500 | Forward speed, energy efficiency, balance stability |
| MO-Swimmer-2d | `MO-Swimmer-2d` | 2 | 8 | 2 | 500 | Forward speed and control efficiency |
| MO-Humanoid | `MO-Humanoid-2d` | 2 | 376 | 17 | 1000 | Running reward and energy efficiency |
| Building-9d | `building_9d` | 9 | 29 | 23 | 480 | Comfort, energy, and ramping rewards for bottom/middle/top zone groups |

Building-9d uses the `OfficeLarge`, `Warm_Marine`, `ElPaso` parameter generator. Its 9 objectives are comfort, energy, and ramping for three zone groups. The implementation groups the zones as bottom `9`, middle `7`, and top `7`, giving `23` HVAC action dimensions and `23 + 6 = 29` observation dimensions.

### Discrete/Proxy Tasks

The discrete benchmark is wrapped as continuous-action proxy environments so BECON, COLA, Q-Pensieve, C-MORL, and GPI-LS can share a common continuous-control interface.

| Display name | BECON env id | Reward dim | Observation dim | Action dim | Horizon | Notes |
|---|---|---:|---:|---:|---:|---|
| Minecart | `Minecart-ContinuousProxy-v0` | 3 | Source-dependent vector | 6 | 1000 | Continuous proxy maps action logits/scalar to discrete Minecart action |
| Fruit-Tree | `Fruit-Tree-ContinuousProxy-v0` | 6 | Source-dependent vector | 2 | 1000 | Continuous proxy over Fruit Tree actions |
| MO-SuperMarioBros | `MO-SuperMarioBros-ContinuousProxy-v0` | 5 | 3840 | 256 | 1000 | RGB observation downsampled to 60 x 64 grayscale |
| MO-Lunar-Lander-4d | `MO-Lunar-Lander-4d` | 4 | 8 | 2 | 500 in `run_discrete.sh` | Continuous Lunar Lander with shaping, terminal, main-fuel, side-fuel objectives |

For Lunar Lander, the wrapped Q-Pensieve environment internally defines a 2000-step limit, but `experiments/run_discrete.sh` exports `CLASSIC_MAX_EPISODE_STEPS=500` by default for the paper-style discrete runs.

## 7. Paper-Ready Implementation Summary

A compact description consistent with the code is:

> BECON uses a shared latent encoder, twin distributional critics, a tanh-squashed Gaussian actor, a history-conditioned belief encoder, and a distributional cost model. The critic predicts per-objective categorical return distributions over 51 atoms and is trained by preference-weighted cross-entropy against projected Bellman targets. The belief module infers the latent task context from recent transitions and decodes both preferences and budgets. The actor optimizes an entropy-regularized scalarized value objective with a context-dependent Lagrange penalty on predicted budget violation. The dual variable is parameterized as a nonnegative function of the fused budget and belief state and is updated by dual ascent through the corresponding minimization loss.

Use the main hyperparameter table for standard benchmark results, and use the drift comparison table when describing hidden preference/budget drift experiments.
