# Data Directory

This directory contains core KDE module scripts and the main dataset for the taxation models.

## Preferred CLI entrypoints

Use the new CLI wrappers under `scripts/cli/` for data generation and sweeps:

- `scripts/cli/price_grid_cli.py` — generate price grids (preferred)
- `scripts/cli/z_grid_cli.py` — generate z grids
- `scripts/cli/run_data_experiments.py` — smoothing/thresholding/N sweeps

See `scripts/cli/README.md` for usage and examples.

## Contents

### Module Scripts (Python Libraries)

These are reusable library modules for kernel density estimation:

1. **`price_kde_module.py`** (16 KB)
   - 2D Price Distribution KDE Module
   - Classes: `PriceKDEConfig`, `PriceKDEResult`
   - Functions: `load_price_data()`, `compute_price_kde()`, `run_price_kde_experiment()`
   - Used for computing 2D KDE on (p_cognitive, p_manual) price distributions

2. **`z_kde_module.py`** (15 KB)
   - 1D Productivity (z_firm_v) KDE Module
   - Classes: `ZKDEConfig`, `ZKDEResult`
   - Functions: `load_z_data()`, `compute_kde()`, `run_kde_experiment()`
   - Used for computing 1D KDE on productivity shock distributions

3. **`generate_price_grid.py`** (12 KB)
   - CLI Utility for Generating Julia-Compatible Price Grids
   - High-level interface that uses `price_kde_module`
   - Exports NPZ files that can be loaded in Julia
   - Has command-line interface with argparse

### Dataset

4. **`acs_individual_5pct_tau0.dta`** (626 MB)
   - Main dataset from American Community Survey (ACS)
   - Contains: `a_cognitive`, `a_manual`, `perwt`, `z_firm_v`
   - Used by all KDE modules for generating empirical distributions

## Usage

### Import Modules in Python

```python
import sys
from pathlib import Path

# Add data directory to path
sys.path.insert(0, str(Path(__file__).parent / "data"))

# Import modules
from price_kde_module import PriceKDEConfig, run_price_kde_experiment
from z_kde_module import ZKDEConfig, run_kde_experiment as run_z_kde_experiment
```

### Generate Price Grid (CLI)

```bash
cd data
python generate_price_grid.py --N 100 --bandwidth 0.03
```

### Use Modules Programmatically

```python
from price_kde_module import PriceKDEConfig, run_price_kde_experiment

# Configure and run
config = PriceKDEConfig(bandwidth=0.03, grid_size=100)
result = run_price_kde_experiment("acs_individual_5pct_tau0.dta", config)

# Access results
Pi = result.price_density  # 2D probability density
pc = result.p_cognitive    # Cognitive price grid
pm = result.p_manual       # Manual price grid
```

## Related Directories

- **`../examples/data/`** - Example data preparation scripts
  - `prepare_kde_data.py` - Basic data preparation
  - `prepare_kde_data_v2.py` - Alternative version
  - `prepare_kde_data_full.py` - Full model with firm productivity

- **`../examples/`** - Tutorial and example scripts
  - `generate_tutorial_data.py` - Tutorial data generator
  - `unified_distributions_tutorial.jl` - Main Julia tutorial
  - Various experiment scripts (`experiment_*.py`)

## Notes

- All Python modules use KDEpy.FFTKDE for fast FFT-based kernel density estimation
- The dataset file is large (626 MB) and should not be committed to version control
- Python cache (`__pycache__/`) is automatically generated and gitignored
- For Julia integration, use `src/load_kde_data.jl` to load NPZ outputs
