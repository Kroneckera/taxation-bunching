# Exact Differences vs N100 Counterparts

This document compares each new N=200 config with its corresponding N=100 config.

## Pair 1: `psd_n100_empirical_g0_z.toml` -> `psd_n200_empirical_g0_z.toml`

Reference N100 file:
- `tutorials/runs/psd_n100_empirical_g0_z/config.toml`

Key differences:
- `[input].grid_size`: `100` -> `200`
- `[input].npz_path`: `data/price_grid_with_z_N100.npz` -> `data/price_grid_with_z_N200.npz`
- `[model].promise_level`: `0.19156871` -> `0.0`
- `[solver].schedule_final_error`: `2e-8` -> `1e-7`
- `[solver].x_prior_ub`: `250.0` -> `50.0`
- `[solver].c_prior_ub`: `60.0` -> `50.0`
- Added `[solver].x_node_points = 5`
- Added `[solver].c_node_points = 5`
- `[experiment].id` and `[experiment].description` updated for N=200 provenance

Unchanged core settings:
- `distribution = "empirical"`
- `use_z = true`
- `gamma = 0.0`
- `zeta = 0.7142857142857143`
- `outside_option = 0.0`
- `solver = "mosek"`, `psd = true`, `enforce_ic = false`

## Pair 2: `psd_n100_empirical_g1_z.toml` -> `psd_n200_empirical_g1_z.toml`

Reference N100 file:
- `tutorials/runs/psd_n100_empirical_g1_z/config.toml`

Key differences:
- `[input].grid_size`: `100` -> `200`
- `[input].npz_path`: `data/price_grid_with_z_N100.npz` -> `data/price_grid_with_z_N200.npz`
- `[solver].schedule_final_error`: `2e-8` -> `1e-7`
- `[solver].x_prior_ub`: `60.0` -> `4.0`
- `[solver].c_prior_ub`: `3.0` -> `5.0`
- Added `[solver].x_node_points = 5`
- Added `[solver].c_node_points = 5`
- `[experiment].id` and `[experiment].description` updated for N=200 provenance

Unchanged core settings:
- `distribution = "empirical"`
- `use_z = true`
- `gamma = 1.0`
- `zeta = 0.7142857142857143`
- `outside_option = "none"`
- `promise_level = 0.0`
- `solver = "mosek"`, `psd = true`, `enforce_ic = false`
