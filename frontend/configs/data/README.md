# Data Generation Configs

These TOML files define reproducible parameters for generating empirical price grids (`Pi`, `pc`, `pm`) and optional `z` distributions.

## Available configs

- `price_grid_with_z_n100.toml`
- `price_grid_with_z_n200.toml`

## Usage

Preferred wrapper CLI:

```bash
python scripts/cli/price_grid_cli.py --config frontend/configs/data/price_grid_with_z_n100.toml
```

Direct generator CLI:

```bash
python data/generate_price_grid.py --config frontend/configs/data/price_grid_with_z_n200.toml
```
