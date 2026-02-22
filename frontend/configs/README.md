# Frontend Configs

Each file in this folder describes exactly one experiment.

## Templates

- `benchmark2d_single.toml` - one 2D experiment run
- `pushforward1d_single.toml` - one 2D->1D experiment run
- `N100/*.toml` - ready-to-run N=100 PSD single-run 2D configs
- `N200/*.toml` - ready-to-run N=200 PSD empirical single-run 2D configs
- `data/*.toml` - reproducible NPZ data-generation configs (N100/N200)

## Notes

- Keep one `gamma` per config.
- Keep one distribution choice (`uniform` or `empirical`) per config.
- Keep one bandwidth per config.
- Duplicate a config file when you need another run variant.
