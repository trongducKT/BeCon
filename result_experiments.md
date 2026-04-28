# Main Results

Source: `main_results/comparison_runs/main`. Values are taken from the latest
`eval_step_*.json` under each `seed1/<algorithm>/results` directory. Datasets
are ordered by increasing objective dimension. Missing results are marked as
`xxx`; artifacts with mismatched `reward_dim` are treated as missing.

| Dataset           | Algorithm  | Feasible HV | Feasible UT | ED        | Mean cost | Feasible front |
| ----------------- | ---------- | ----------- | ----------- | --------- | --------- | -------------- |
| MO-Ant-2d         | LCMORL     | 7.683e+06   | 2567.9873   | 1158.1196 | 0.0013    | 46             |
| MO-Ant-2d         | COLA       | 6.768e+06   | 2408.3706   | 1231.6636 | 0.0021    | 48             |
| MO-Ant-2d         | Q-Pensieve | 5.441e+06   | 2189.1702   | 1028.0221 | 0.0028    | 15             |
| MO-Ant-2d         | C-MORL     | 2.565e+05   | 506.4854    | 0.0000    | 9.054e-05 | 1              |
| MO-HalfCheetah-2d | LCMORL     | 5.673e+06   | 2350.9263   | 982.6317  | 7.882e-04 | 82             |
| MO-HalfCheetah-2d | COLA       | 5.376e+06   | 2267.8894   | 244.3706  | 0.0019    | 38             |
| MO-HalfCheetah-2d | Q-Pensieve | 5.612e+06   | 2301.8706   | 787.3596  | 0.0013    | 52             |
| MO-HalfCheetah-2d | C-MORL     | 1.255e+06   | 1500.0981   | 1.9086    | 6.916e-06 | 3              |
| MO-Hopper-2d      | LCMORL     | 1.289e+07   | 3525.4727   | 241.7372  | 0.0079    | 12             |
| MO-Hopper-2d      | COLA       | 0.0000      | 0.0000      | 1170.1781 | 0.0165    | 0              |
| MO-Hopper-2d      | Q-Pensieve | 2.548e+06   | 1496.7170   | 604.4161  | 0.0042    | 53             |
| MO-Hopper-2d      | C-MORL     | 1.164e+05   | 368.1632    | 101.1328  | 1.755e-05 | 5              |
| MO-Humanoid       | LCMORL     | 2.037e+07   | 4625.8584   | 36.6487   | 9.343e-05 | 6              |
| MO-Humanoid       | COLA       | 8.978e+06   | 3129.2991   | 0.0000    | 7.200e-04 | 1              |
| MO-Humanoid       | Q-Pensieve | 1.260e+07   | 3444.4583   | 1150.9343 | 5.978e-04 | 6              |
| MO-Humanoid       | C-MORL     | 89853.1188  | 307.3476    | 13.5719   | 5.359e-05 | 2              |
| MO-Swimmer-2d     | LCMORL     | 6711.0049   | 96.3782     | 3.9458    | 5.654e-05 | 110            |
| MO-Swimmer-2d     | COLA       | 8465.1203   | 99.7463     | 10.7216   | 6.549e-04 | 48             |
| MO-Swimmer-2d     | Q-Pensieve | 15633.6274  | 119.4945    | 23.8841   | 0.0011    | 93             |
| MO-Swimmer-2d     | C-MORL     | 5448.7399   | 91.2263     | 13.8619   | 2.368e-04 | 8              |
| MO-Ant-3d         | LCMORL     | 9.975e+09   | 2045.2821   | 1576.8547 | 0.0014    | 140            |
| MO-Ant-3d         | COLA       | 7.205e+09   | 1910.7015   | 1236.5016 | 0.0047    | 72             |
| MO-Ant-3d         | Q-Pensieve | 2.176e+09   | 1237.4857   | 851.0717  | 0.0037    | 65             |
| MO-Ant-3d         | C-MORL     | 4.360e+05   | 672.6539    | 13.0971   | 4.830e-05 | 6              |
| MO-Walker2d-3d    | LCMORL     | 5.599e+09   | 1753.1158   | 471.5400  | 6.047e-04 | 175            |
| MO-Walker2d-3d    | COLA       | 6.130e+09   | 1757.7865   | 687.8150  | 0.0021    | 143            |
| MO-Walker2d-3d    | Q-Pensieve | 5.344e+09   | 1692.2832   | 650.9243  | 0.0024    | 86             |
| MO-Walker2d-3d    | C-MORL     | 4.120e+08   | 854.5170    | 0.0000    | 3.951e-05 | 1              |
| MO-Ant-4d         | LCMORL     | 4.904e+14   | 4683.0078   | 93.1731   | 0.0015    | 28             |
| MO-Ant-4d         | COLA       | 2.353e+14   | 3893.7378   | 137.3620  | 0.0035    | 6              |
| MO-Ant-4d         | Q-Pensieve | 2.442e+14   | 3863.5349   | 356.3008  | 0.0030    | 41             |
| MO-Ant-4d         | C-MORL     | 1.692e+13   | 2026.8612   | 65.4956   | 1.347e-04 | 2              |
| MO-Ant-5d         | LCMORL     | 3.487e+16   | 2035.8667   | 1189.2666 | 4.000e-04 | 102            |
| MO-Ant-5d         | COLA       | 1.739e+16   | 1791.1959   | 783.9364  | 9.468e-04 | 75             |
| MO-Ant-5d         | Q-Pensieve | 2.548e+16   | 1910.6097   | 930.2936  | 0.0011    | 66             |
| MO-Ant-5d         | C-MORL     | 8.982e+14   | 1605.2838   | 42.8137   | 5.694e-05 | 7              |
| MO-HalfCheetah-5d | LCMORL     | 1.141e+17   | 2846.9597   | 3059.5933 | 0.0017    | 109            |
| MO-HalfCheetah-5d | COLA       | 3.878e+16   | 2606.5754   | 3138.4504 | 0.0048    | 65             |
| MO-HalfCheetah-5d | Q-Pensieve | 1.735e+16   | 1936.1764   | 1166.7927 | 0.0027    | 66             |
| MO-HalfCheetah-5d | C-MORL     | 0.0000      | 0.0000      | 0.0000    | 0.0000    | 0              |
| Building-9d       | LCMORL     | 6.857e+31   | 3441.8701   | 195.8216  | 8.475e-04 | 21             |
| Building-9d       | COLA       | 5.978e+31   | 3399.2366   | 362.1852  | 0.0056    | 32             |
| Building-9d       | Q-Pensieve | 5.694e+31   | 3383.2876   | 226.8605  | 0.0066    | 27             |
| Building-9d       | C-MORL     | 5.674e+31   | 3384.6411   | 249.5277  | 2.187e-04 | 9              |

## Selected Sensitivity Results

Source: `main_results/comparison_runs/ablation/selected_sensitivity`. Values are taken from the latest
`eval_step_*.json` under each `seed1/<value>/results` directory.

### History Length

| Dataset           | History length | Feasible HV | Feasible UT | ED        | Mean cost | Feasible front |
| ----------------- | -------------- | ----------- | ----------- | --------- | --------- | -------------- |
| MO-HalfCheetah-2d | 0              | 5.676e+06   | 2340.3774   | 802.3267  | 9.449e-04 | 80             |
| MO-HalfCheetah-2d | 2              | 5.725e+06   | 2339.0386   | 1002.1895 | 8.447e-04 | 70             |
| MO-HalfCheetah-2d | 4              | 5.653e+06   | 2339.1692   | 1011.5315 | 8.852e-04 | 74             |
| MO-HalfCheetah-2d | 8              | 5.776e+06   | 2332.7603   | 868.6047  | 9.378e-04 | 84             |
| MO-HalfCheetah-2d | 16             | 5.763e+06   | 2336.9866   | 993.5311  | 9.307e-04 | 78             |
| MO-Ant-4d         | 0              | 3.687e+14   | 4355.4355   | 113.8530  | 0.0017    | 27             |
| MO-Ant-4d         | 2              | 3.385e+14   | 4270.8721   | 115.3474  | 0.0017    | 26             |
| MO-Ant-4d         | 4              | 2.346e+14   | 3876.3977   | 190.9099  | 0.0018    | 11             |
| MO-Ant-4d         | 8              | 3.304e+14   | 4248.5127   | 115.6350  | 0.0017    | 20             |
| MO-Ant-4d         | 16             | 3.006e+14   | 4142.3853   | 129.7620  | 0.0018    | 16             |
| MO-HalfCheetah-5d | 0              | 3.325e+16   | 2369.1094   | 2308.2983 | 0.0015    | 101            |
| MO-HalfCheetah-5d | 2              | 9.502e+16   | 2682.3206   | 2253.5759 | 0.0015    | 95             |
| MO-HalfCheetah-5d | 4              | 7.574e+16   | 2635.5847   | 2670.6367 | 0.0015    | 89             |
| MO-HalfCheetah-5d | 8              | 5.762e+16   | 2250.9009   | 1578.3344 | 0.0011    | 115            |
| MO-HalfCheetah-5d | 16             | 8.435e+16   | 2584.6636   | 2170.7666 | 0.0015    | 80             |

### Intent Mix

| Dataset           | Intent mix | Feasible HV | Feasible UT | ED        | Mean cost | Feasible front |
| ----------------- | ---------- | ----------- | ----------- | --------- | --------- | -------------- |
| MO-HalfCheetah-2d | 0.0        | 5.694e+06   | 2343.0554   | 835.9928  | 9.529e-04 | 92             |
| MO-HalfCheetah-2d | 0.25       | 5.703e+06   | 2342.7009   | 854.9639  | 8.685e-04 | 75             |
| MO-HalfCheetah-2d | 0.5        | 5.655e+06   | 2341.0435   | 1007.3318 | 8.768e-04 | 103            |
| MO-HalfCheetah-2d | 0.75       | 5.724e+06   | 2323.6707   | 963.2999  | 8.656e-04 | 107            |
| MO-HalfCheetah-2d | 1.0        | 5.714e+06   | 2297.3079   | 865.8417  | 7.913e-04 | 90             |
| MO-Ant-4d         | 0.0        | 3.657e+14   | 4351.4072   | 135.0599  | 0.0017    | 6              |
| MO-Ant-4d         | 0.25       | 3.647e+14   | 4344.3418   | 191.9707  | 0.0019    | 27             |
| MO-Ant-4d         | 0.5        | 3.504e+14   | 4300.7432   | 129.3904  | 0.0017    | 17             |
| MO-Ant-4d         | 0.75       | 3.573e+14   | 4331.5381   | 143.2887  | 0.0017    | 14             |
| MO-Ant-4d         | 1.0        | 3.684e+14   | 4362.4561   | 141.7525  | 0.0016    | 10             |
| MO-HalfCheetah-5d | 0.0        | 3.548e+16   | 2378.0535   | 2417.5598 | 0.0016    | 89             |
| MO-HalfCheetah-5d | 0.25       | 7.427e+16   | 2540.9211   | 2444.7783 | 0.0018    | 69             |
| MO-HalfCheetah-5d | 0.5        | 8.552e+16   | 2555.4136   | 2284.1682 | 0.0015    | 108            |
| MO-HalfCheetah-5d | 0.75       | 7.622e+16   | 2418.9800   | 1938.9097 | 0.0012    | 108            |
| MO-HalfCheetah-5d | 1.0        | 0.0000      | 1617.8655   | 323.8648  | 2.095e-04 | 94             |

### Preference Drift

| Dataset           | Preference drift | Feasible HV | Feasible UT | ED        | Mean cost | Feasible front |
| ----------------- | ---------------- | ----------- | ----------- | --------- | --------- | -------------- |
| MO-HalfCheetah-2d | 0.05             | 5.661e+06   | 2339.4055   | 794.2342  | 8.991e-04 | 52             |
| MO-HalfCheetah-2d | 0.1              | 5.787e+06   | 2341.8669   | 994.4227  | 8.257e-04 | 86             |
| MO-HalfCheetah-2d | 0.2              | 5.790e+06   | 2339.3274   | 982.7709  | 8.184e-04 | 83             |
| MO-HalfCheetah-2d | 0.4              | 5.728e+06   | 2338.0657   | 1000.6793 | 8.749e-04 | 65             |
| MO-Ant-4d         | 0.05             | 3.680e+14   | 4354.5933   | 122.6890  | 0.0016    | 11             |
| MO-Ant-4d         | 0.1              | 3.407e+14   | 4271.8008   | 124.3665  | 0.0016    | 22             |
| MO-Ant-4d         | 0.2              | 3.744e+14   | 4369.0186   | 142.4343  | 0.0016    | 19             |
| MO-Ant-4d         | 0.4              | 3.281e+14   | 4236.8301   | 153.5485  | 0.0018    | 11             |
| MO-HalfCheetah-5d | 0.05             | 7.721e+16   | 2521.1616   | 2312.4087 | 0.0017    | 110            |
| MO-HalfCheetah-5d | 0.1              | 9.184e+16   | 2662.6450   | 2699.6223 | 0.0015    | 99             |
| MO-HalfCheetah-5d | 0.2              | 7.353e+16   | 2405.2234   | 2012.3770 | 0.0015    | 118            |
| MO-HalfCheetah-5d | 0.4              | 9.484e+16   | 2668.4617   | 2461.9238 | 0.0014    | 100            |

## LCMORL Ablation Results

Source: `main_results/comparison_runs/ablation/lcmorl`. Values are taken from the latest
`eval_step_*.json` under each `seed1/<variant>/results` directory.

| Dataset           | Variant           | Feasible HV | Feasible UT | ED        | Mean cost | Feasible front |
| ----------------- | ----------------- | ----------- | ----------- | --------- | --------- | -------------- |
| MO-Ant-2d         | belief_feasible   | 5.790e+06   | 2224.9741   | 874.7841  | 0.0015    | 45             |
| MO-Ant-2d         | observed_only     | 5.695e+06   | 2224.5486   | 782.7374  | 0.0016    | 39             |
| MO-Ant-2d         | no_history_belief | 5.115e+06   | 2100.4326   | 817.8217  | 0.0015    | 38             |
| MO-Ant-2d         | no_feasibility    | 5.633e+06   | 2203.8162   | 734.0213  | 0.0016    | 34             |
| MO-HalfCheetah-2d | belief_feasible   | 5.737e+06   | 2342.0645   | 919.4054  | 8.065e-04 | 80             |
| MO-HalfCheetah-2d | observed_only     | 5.675e+06   | 2346.6943   | 506.6201  | 9.243e-04 | 68             |
| MO-HalfCheetah-2d | no_history_belief | 5.648e+06   | 2341.9419   | 949.9956  | 9.236e-04 | 82             |
| MO-HalfCheetah-2d | no_feasibility    | 5.789e+06   | 2340.1614   | 972.6747  | 8.817e-04 | 92             |
| MO-Hopper-2d      | belief_feasible   | 1.124e+07   | 3324.3352   | 199.4805  | 0.0076    | 15             |
| MO-Hopper-2d      | observed_only     | 1.290e+07   | 3486.3743   | 318.3567  | 0.0073    | 25             |
| MO-Hopper-2d      | no_history_belief | 1.312e+07   | 3557.4807   | 226.5260  | 0.0075    | 12             |
| MO-Hopper-2d      | no_feasibility    | 0.0000      | 0.0000      | 586.5529  | 0.0125    | 0              |
| MO-Ant-3d         | belief_feasible   | 7.377e+09   | 1823.9502   | 1178.8444 | 0.0014    | 134            |
| MO-Ant-3d         | observed_only     | 6.163e+09   | 1712.0898   | 965.7586  | 0.0020    | 116            |
| MO-Ant-3d         | no_history_belief | 6.629e+09   | 1758.6239   | 1002.8491 | 0.0019    | 110            |
| MO-Ant-3d         | no_feasibility    | 7.032e+09   | 1797.6434   | 1026.2784 | 0.0013    | 106            |
| MO-Ant-4d         | belief_feasible   | 3.561e+14   | 4335.5391   | 59.7112   | 0.0015    | 11             |
| MO-Ant-4d         | observed_only     | 3.739e+14   | 4380.3179   | 111.5403  | 0.0017    | 15             |
| MO-Ant-4d         | no_history_belief | 3.374e+14   | 4276.8892   | 123.9317  | 0.0015    | 4              |
| MO-Ant-4d         | no_feasibility    | 2.942e+14   | 4123.2930   | 176.0795  | 0.0019    | 17             |
| MO-Ant-5d         | belief_feasible   | 2.594e+16   | 1906.1830   | 684.2350  | 2.552e-04 | 97             |
| MO-Ant-5d         | observed_only     | 3.013e+16   | 1991.0905   | 1259.3416 | 6.514e-04 | 90             |
| MO-Ant-5d         | no_history_belief | 2.400e+16   | 1889.7345   | 827.1796  | 5.305e-04 | 104            |
| MO-Ant-5d         | no_feasibility    | 2.563e+16   | 1897.4669   | 529.7717  | 2.388e-04 | 94             |
| MO-HalfCheetah-5d | belief_feasible   | 6.290e+16   | 2308.1260   | 1757.7194 | 0.0013    | 109            |
| MO-HalfCheetah-5d | observed_only     | 3.872e+16   | 2425.3049   | 2494.0103 | 0.0017    | 97             |
| MO-HalfCheetah-5d | no_history_belief | 4.242e+16   | 2330.4897   | 2192.9421 | 0.0017    | 91             |
| MO-HalfCheetah-5d | no_feasibility    | 9.278e+16   | 2615.2173   | 2494.3052 | 0.0016    | 95             |

## Architecture Ablation Results

Source: `main_results/comparison_runs/ablation/arch_loco`. Values are taken from the latest
`eval_step_*.json` under each `<dataset>/<architecture>` directory.

| Dataset           | Architecture | Feasible HV | Feasible UT | ED       | Mean cost | Feasible front |
| ----------------- | ------------ | ----------- | ----------- | -------- | --------- | -------------- |
| MO-HalfCheetah-2d | mlp          | 5.673e+06   | 2348.1111   | 997.9010 | 7.969e-04 | 87             |
| MO-HalfCheetah-2d | gru          | 5.797e+06   | 2351.6008   | 995.3375 | 7.931e-04 | 78             |
| MO-HalfCheetah-2d | tcn          | 5.778e+06   | 2344.2485   | 856.9921 | 8.011e-04 | 88             |
| MO-HalfCheetah-2d | transformer  | 5.775e+06   | 2345.6582   | 964.7704 | 8.198e-04 | 94             |
| MO-Walker2d-3d    | mlp          | 3.450e+09   | 1602.4871   | 220.6025 | 3.301e-04 | 94             |
| MO-Walker2d-3d    | gru          | 4.985e+09   | 1701.3141   | 416.7473 | 5.306e-04 | 95             |
| MO-Walker2d-3d    | tcn          | 4.710e+09   | 1687.7520   | 387.3256 | 6.425e-04 | 118            |
| MO-Walker2d-3d    | transformer  | 3.941e+09   | 1625.0945   | 278.7369 | 4.950e-04 | 133            |
| MO-Ant-4d         | mlp          | 4.189e+14   | 4489.5947   | 122.6515 | 0.0016    | 26             |
| MO-Ant-4d         | gru          | 4.103e+14   | 4464.4336   | 160.2259 | 0.0016    | 22             |
| MO-Ant-4d         | tcn          | 4.418e+14   | 4564.2949   | 132.1105 | 0.0016    | 15             |
| MO-Ant-4d         | transformer  | 4.351e+14   | 4545.0244   | 109.1006 | 0.0016    | 22             |
