# N200 Frontend Configs

Single-run `mode = "2d"` configs for **working** N=200 PSD empirical variants.

## Included variants

- `psd_n200_empirical_g0_z.toml`
- `psd_n200_empirical_g1_z.toml`

## Provenance (working tutorial runs)

- `tutorials/runs/20260131/benchmark_psd_n200_empirical_g0_z_mosek_points5_clb0_cub50_full_ckpt_eps1e7/config.toml`
- `tutorials/runs/20260131/benchmark_psd_n200_empirical_g1_z_mosek_points5_tuned_full_ckpt_eps1e7/config.toml`

Each source run has:
- solver solution file (`solutions/solver/solver_empirical_gamma*_N200.jld2`)
- solver plots (`plots/solver/solver_empirical_gamma*_N200_*.png`)

## Note on requested 4 variants

Only these 2 N=200 PSD empirical runs were found in tutorials with both solution and plots.
No working N=200 PSD empirical `use_z = false` runs were found.

See `DIFF_VS_N100.md` for exact differences against corresponding N=100 configs.
