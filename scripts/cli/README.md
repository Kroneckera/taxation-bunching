# Data Generation CLI (Python)

These CLIs are the preferred entrypoints for KDE data preparation. They write outputs to `data/processed/` for single runs and to `tutorials/runs/` for sweep experiments.

All commands assume a Python environment is activated:

```bash
python -m venv .venv
source .venv/bin/activate
# or: conda activate bunching
```

## 1) Price Grid Generation

`scripts/cli/price_grid_cli.py` wraps `data/generate_price_grid.py` and writes to `data/processed/` by default.

```bash
python scripts/cli/price_grid_cli.py --grid-size 100 --bandwidth 0.03 --with-z
```

Examples:

```bash
# Default (N=50, bw=0.03), no z
python scripts/cli/price_grid_cli.py

# N=100 with z distribution
python scripts/cli/price_grid_cli.py \
  --grid-size 100 \
  --bandwidth 0.03 \
  --with-z

# Custom quantiles and output path
python scripts/cli/price_grid_cli.py \
  --grid-size 100 \
  --bandwidth 0.02 \
  --lower-quantile 0.01 \
  --upper-quantile 0.99 \
  --output data/processed/price_grid_custom.npz
```

## 2) Z Grid Generation

`scripts/cli/z_grid_cli.py` generates a standalone z distribution.

```bash
python scripts/cli/z_grid_cli.py --grid-size 10000 --bandwidth 0.01
```

Examples:

```bash
# Default z grid (M=10000)
python scripts/cli/z_grid_cli.py

# Smaller z grid
python scripts/cli/z_grid_cli.py --grid-size 2000 --bandwidth 0.02
```

## 3) Data Generation Sweeps (Experiments)

`scripts/cli/run_data_experiments.py` runs sweeps for:
- **Smoothing** (bandwidth)
- **Thresholding** (quantile clamps)
- **Grid size** (N)

It writes outputs under `tutorials/runs/YYYYMMDD/<experiment_id>/`.

```bash
python scripts/cli/run_data_experiments.py \
  --config configs/experiments/data_generation.toml
```

Key outputs:
- `solutions/` — generated NPZ files
- `metrics/` — summary JSON (Pi min/max/sum, z stats)
- `plots/` — diagnostics (if enabled in config)
- `manifest.csv` — parameters for each run

### Config file

See `configs/experiments/data_generation.toml` for sweep definitions and defaults. Price and z sweeps are separated, but still grouped into the same three categories.

- **Smoothing**:
  - Price bandwidths: `sweeps.smoothing.bandwidths`
  - Z bandwidths: `sweeps.smoothing.z_bandwidths` (price fixed with `sweeps.smoothing.z_price_bandwidth`)
- **Thresholding**:
  - Price pairs: `sweeps.thresholding.price_pairs`
  - Z pairs: `sweeps.thresholding.z_pairs` (price fixed with `z_price_lower_quantile` / `z_price_upper_quantile`)

Notes:
- Set `plots.enabled = true` to generate diagnostic plots using `scripts/plot_kde_data.py` (price density) and `scripts/plot_z_distribution.py` (productivity).
- Z plots are skipped for the grid-size sweep to avoid implying dependence on N.
- Diagnostic plots do **not** enforce the publication style. Use `docs/plotting_guideline.md` for final figures.
- Tutorial notebook: `tutorials/tutorial_02_data_generation/data_generation_experiments.ipynb`
- Guide: `docs/data_generation.md`

## 4) Benchmark Experiments (Julia)

`scripts/cli/run_benchmark_experiments.jl` runs the unified benchmark suite for
uniform and empirical grids.

Recommended starting point (N=50, uniform gamma=0 only):

```bash
julia --project=. scripts/cli/run_benchmark_experiments.jl \
  --config configs/experiments/benchmark_sanity_n50.toml
```

Defaults in `configs/experiments/benchmark_sanity_n50.toml`:
- **No PSD / no IC**: `psd = false`, `enforce_ic = false`.
- **Promise + outside option**: `promise_level = 0.0` (default if unset), `outside_option = 0.0`.
- **Consumption lower bound**: `c_lower = "none"`.
- **Bounds**: `x_lower_bound = 1e-7`, `x_prior_ub = 50.0`, `c_prior_ub = 50.0`.
- **Schedule**: `schedule_final_error = 2e-8`.
- **Optional runtime cap** (for smoke checks):
  - `max_attempts_per_step = <int>` limits repeated approximation refinements per schedule step.
  - `allow_nonproper_stop = true` permits continuing with the current iterate when the cap is reached.
- **Approximation grid**:
  - `solver.x_node_points` — override initial tangent points for `xc`/`xm`.
  - `solver.c_node_points` — override initial tangent points for `c`/`c0`.
- **Checkpointing (optional)**:
  - `solver.checkpoint_each_iter = true` saves a JLD2 checkpoint every iteration.
  - `solver.checkpoint_dir = "solutions/solver/checkpoints"` controls the output folder (relative to run root unless absolute).
- **Resume from checkpoint (optional)**:
  - `solver.resume_from_checkpoint = "/path/to/iter_XXXX_eps_...jld2"` to warm-start from a checkpoint.
  - `solver.resume_schedule_from_checkpoint = true` sets `schedule_init_error` to the checkpoint epsilon before building the schedule.
- **Empirical z override**: set `empirical.use_z = false` to force `z=1` even if the NPZ includes `z_vals`.

```bash
julia --project=. scripts/cli/run_benchmark_experiments.jl \
  --config configs/experiments/benchmark.toml
```

Example enabling per-iteration checkpoints (add to your config):

```toml
[solver]
checkpoint_each_iter = true
checkpoint_dir = "solutions/solver/checkpoints"
```

Example resuming from a checkpoint (add to your config):

```toml
[solver]
resume_from_checkpoint = "tutorials/runs/20260131/.../checkpoints/solver_empirical_gamma0_N200/iter_0010_eps_0.003125_status_FEASIBLE_POINT.jld2"
resume_schedule_from_checkpoint = true
```

## 5) 2D->1D Pushforward + 1D Solve (Julia)

`scripts/cli/run_1d_pushforward.jl` runs the 2D->1D pushforward (effective price),
applies 1D KDE, and optionally solves the 1D Mirrlees problem - all driven by a
TOML config.

Notes:
- `inputs.mode = "grid"` uses the 2D grid (pc, pm, Pi) from NPZ or uniform grid.
- `inputs.mode = "samples"` uses a samples NPZ with `p_eff` (or `pc`/`pm`) and optional `weights`.
- `kde.bandwidths = [...]` runs a sweep and writes one inputs file per bandwidth.

Recommended starting point (empirical N=200):

```bash
julia --project=. scripts/cli/run_1d_pushforward.jl \
  --config configs/experiments/push_2d_to_1d_empirical_n200.toml
```

Uniform example (pushforward only, no solve):

```bash
julia --project=. scripts/cli/run_1d_pushforward.jl \
  --config configs/experiments/push_2d_to_1d_uniform_n50.toml
```

Outputs:
- `solutions/inputs/` - 1D grid and KDE density
- `solutions/solver/` - 1D solver outputs (if enabled)
- `plots/` - diagnostics (if enabled)
- `metrics/summary.csv` - summary stats (if solver ran)


Outputs are written under `tutorials/runs/YYYYMMDD/<experiment_id>/`.

Reference: `docs/benchmark.md`

## 6) Welfare Summary (Julia)

`scripts/cli/compute_welfare.jl` scans run directories, loads solver outputs,
and writes a CSV summary of promised utility (normalized by total mass).

Example (empirical IC/PSD runs only):

```bash
julia --project=. scripts/cli/compute_welfare.jl \
  --runs-root tutorials/runs \
  --output tutorials/runs/20260204/welfare_empirical_ic/summary.csv \
  --empirical-only --psd-only
```

Notes:
- Use `--run-dir` with a comma-separated list to target specific runs.
- `--pattern` filters run paths by substring.
