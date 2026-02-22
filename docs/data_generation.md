# Data Generation Guide

This guide documents how we generate KDE-based data inputs for the models and how to run the standard data experiments (smoothing, thresholding, and grid size).

## Overview

We produce two kinds of data objects:

- **Price grid**: a 2D KDE over \((p_c, p_m)\) on an \(N \times N\) grid.
- **Productivity grid (z)**: a 1D KDE over \(z\) on an \(M\)-point grid.

These objects are stored as Julia-compatible `.npz` files and consumed by the solver.

## Key inputs

- ACS file: `data/acs_individual_5pct_tau030_eta11.dta`
- Price KDE module: `data/price_kde_module.py`
- Z KDE module: `data/z_kde_module.py`

## CLI entrypoints

Use the wrapper CLIs in `scripts/cli/`:

- `scripts/cli/price_grid_cli.py` — generate a single price grid
- `scripts/cli/z_grid_cli.py` — generate a single z grid
- `scripts/cli/run_data_experiments.py` — run all sweeps and collect plots/metrics

Environment reminder:

```bash
python -m venv .venv
source .venv/bin/activate
# or: conda activate bunching
```

## Standard experiment sweeps

The default sweeps are defined in `configs/experiments/data_generation.toml`. Price and z sweeps are run separately, but still grouped into the same three categories: smoothing, thresholding, and grid size.

## Default clamping thresholds

- **Price grid**: lower quantile `0.05`, upper quantile `1.00`.
- **Z grid**: lower quantile `0.01`, upper quantile `0.99`.

### 1) Smoothing (bandwidth sweep)

- **Price smoothing**:
  - Fix: `N=50`, quantiles `[0.05, 1.00]`
  - Vary: `bandwidths = [0.02, 0.03, 0.05]`
- **Z smoothing** (separate from price):
  - Fix: price bandwidth `z_price_bandwidth = 0.03`
  - Vary: `z_bandwidths = [0.005, 0.01, 0.02]`
  - Z thresholds use the default clamps unless overridden

### 2) Thresholding (quantile sweep)

- **Price thresholds**:
  - Fix: `N=50`, bandwidth `0.03`
  - Vary: `price_pairs = [[0.00, 1.00], [0.05, 1.00], [0.10, 1.00]]`
- **Z thresholds** (separate from price):
  - Fix: price clamps `z_price_lower_quantile = 0.05`, `z_price_upper_quantile = 1.00`
  - Vary: `z_pairs = [[0.00, 1.00], [0.01, 0.99], [0.05, 0.95]]`
  - Z bandwidth uses the default unless overridden per pair

### 3) Grid size (N sweep)

- Fix: bandwidth `0.03`, quantiles `[0.05, 1.00]`
- Vary: `N in [20, 50, 100, 200]`
- **No z plots here** (z is independent of N)

## Outputs and locations

Sweep runs are written under:

```
tutorials/runs/YYYYMMDD/data_generation_sweeps/
  solutions/   # NPZ outputs
  metrics/     # JSON summaries
  plots/       # diagnostic plots
  manifest.csv # sweep parameters
```

## Plotting

- Price density plots show both price coordinates and ability coordinates.
- Z plots are separate and only shown for smoothing and thresholding.
- For publication figures, follow `docs/plotting_guideline.md`.

## One-command run

```bash
python scripts/cli/run_data_experiments.py --config configs/experiments/data_generation.toml
```

## Customization checklist

- Change sweeps in `configs/experiments/data_generation.toml`.
- Price smoothing: edit `sweeps.smoothing.bandwidths`.
- Z smoothing: edit `sweeps.smoothing.z_bandwidths` (price fixed with `z_price_bandwidth`).
- Price thresholding: edit `sweeps.thresholding.price_pairs`.
- Z thresholding: edit `sweeps.thresholding.z_pairs`.
