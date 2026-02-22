# Benchmark Experiments

This guide documents the benchmark experiment runner that unifies uniform and empirical runs under the same framework.

## Entry point

```bash
julia --project=. scripts/cli/run_benchmark_experiments.jl --help
```

## Configuration

The runner reads `configs/experiments/benchmark.toml`. Key sections:

- `[uniform]` — grid size, bounds, and gammas.
- `[empirical]` — grid size, gammas, NPZ path/template, auto-generation settings, and `use_z` to toggle productivity heterogeneity.
- `[solver]` — solver choice, PSD flag, schedule parameters, and consumption floors.
- `[plots]` — enable/disable plots and DPI.

Solver settings are per task. For different gamma-specific bounds, create separate configs with `gammas = [0.0]` or `gammas = [1.0]` and set the values you want in each file.

- `outside_option` sets \( \underline{\mathcal U} \) (use `"none"` to disable).
- `promise_level` sets the promise-keeping constraint \(U\) (use `"none"` to disable; default is 0.0).
- `x_prior_ub` sets the upper bound for effort nodes.
- `x_lower_bound` sets the lower bound for effort nodes (default `1e-7`).
- `c_prior_ub` sets the upper bound for \(c\).
- `c_lower` sets the lower bound for \(c\) (use `"none"` to disable).
- `max_attempts_per_step` optionally caps repeated approximation refinements per schedule step.
- `allow_nonproper_stop = true` allows capped runs to proceed with an approximate iterate (use for smoke checks only).
 - `empirical.use_z = false` forces \(z=1\) even if the NPZ includes `z_vals`/`z_dist`.

### Empirical NPZ resolution

If `empirical.npz_path` is empty, the runner searches for:

```
empirical.npz_search_paths + empirical.npz_template
```

If the file is missing and `auto_generate = true`, it calls:

```bash
python scripts/cli/price_grid_cli.py ...
```

Set `empirical.python_executable` in the benchmark config if `python` is not on PATH.

The output is written to the first search path (default `data/processed`).

## Outputs

Runs are written under:

```
tutorials/runs/YYYYMMDD/<experiment_id>/
  config.toml
  inputs.json
  solutions/
  plots/
  metrics/summary.csv
  manifest.csv
  logs/
```

## Notes

- For numerical stability, the benchmark runner rescales \(\Pi\) from mass to density using the grid cell area (so \(\sum \Pi\) is no longer 1, but the integral is).
- Plots follow `docs/plotting_guideline.md` (Plots.jl fallback).
