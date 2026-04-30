# GPI-LS Baseline

This package is a standalone copy of the GPI-LS implementation from
`MORL-Generalization`, with a local launcher that uses this repository's
environment registrations and comparison output format.

Run one environment:

```bash
python -m GPI_LS.main --env-id MO-Hopper-2d --reward-dim 2 --total-steps 500000 --output-dir comparison_runs/gpi_ls_test
```

Run the grouped benchmark suites:

```bash
bash experiments/run_gpils_all.sh
```

