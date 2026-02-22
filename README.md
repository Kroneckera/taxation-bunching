# revision_repo

Reproducible deliverable for the multidimensional-skill taxation project.

This repo is curated to run on generic Linux/macOS machines without HPC-specific `module load` commands, while keeping compatibility with commercial solvers when available.

## What is included

- Core model and solver code: `src/`
- Project docs and paper context: `docs/`
- Frontend experiment + plotting entrypoints: `frontend/`
- CLI experiment workflows: `scripts/cli/`
- Configuration files: `frontend/configs/`, `configs/experiments/`, `configs/calibration.toml`
- Data generation utilities: `data/generate_price_grid.py`, `data/price_kde_module.py`, `data/z_kde_module.py`
- Small reproducibility inputs:
  - `data/price_grid_with_z_N20.npz`
  - `data/price_grid_with_z_N50.npz`
  - `data/price_grid_with_z_N100.npz`
  - `data/price_grid_with_z_N200.npz`

## What is excluded

- Large raw ACS `.dta` files
- Local caches (`data/cache`, `data/price_grid_cache`, `data/z_cache*`)
- Historical output folders (`tutorials/runs/...`)

## Project layout

- `frontend/cli/run_experiment.py`: main single-run launcher (2D benchmark or 1D pushforward)
- `frontend/cli/run_2d_experiment.jl`: 2D benchmark runner
- `frontend/cli/run_1d_pushforward.jl`: 2D->1D pushforward + optional 1D solve
- `scripts/cli/run_benchmark_experiments.jl`: dated run layout benchmark suite
- `scripts/cli/run_data_experiments.py`: data-generation sweeps
- `frontend/plot/*.py`: figure scripts from solver outputs and NPZ data

## Environment Setup (Linux + macOS)

Run all commands from repo root unless stated otherwise.

This project uses both Python and Julia:

- Python: runs the experiment dispatcher (`frontend/cli/run_experiment.py`), plotting scripts, and data utilities.
- Julia: runs the solvers, and is also used by some plotting scripts to read `.jld2` outputs.

Recommended versions:
- Julia 1.10.x (the included `Manifest.toml` was generated with Julia 1.10.4)
- Python 3.10 (pinned in `environment.yml`)

### 0) System prerequisites

- `git`, `curl`, `bash`, `tar`, compiler toolchain
- Recommended shell: `bash` or `zsh`

Linux examples:

```bash
# Debian/Ubuntu
sudo apt-get update
sudo apt-get install -y build-essential curl git

# Fedora/RHEL (dnf)
sudo dnf install -y gcc gcc-c++ make curl git
```

macOS examples:

```bash
# Command line build tools
xcode-select --install

# Optional but recommended package manager
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install git curl
```

### 1) Install Miniforge (primary Python path)

Linux:

```bash
curl -L -o ~/miniforge.sh \
  "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh"
bash ~/miniforge.sh -b -p "$HOME/miniforge3"
eval "$("$HOME/miniforge3/bin/conda" shell.bash hook)"
```

macOS:

First check your CPU architecture:

```bash
uname -m
```

- `arm64` means Apple Silicon (M1/M2/M3)
- `x86_64` means Intel (or an Apple Silicon terminal running under Rosetta)

Apple Silicon (arm64):

```bash
curl -L -o ~/miniforge.sh \
  "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-arm64.sh"
bash ~/miniforge.sh -b -p "$HOME/miniforge3"
eval "$("$HOME/miniforge3/bin/conda" shell.zsh hook)"
```

Intel (x86_64):

```bash
curl -L -o ~/miniforge.sh \
  "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-x86_64.sh"
bash ~/miniforge.sh -b -p "$HOME/miniforge3"
eval "$("$HOME/miniforge3/bin/conda" shell.zsh hook)"
```

If your shell is bash, replace `shell.zsh` with `shell.bash`.

Note: `eval "$(conda shell.<bash|zsh> hook)"` enables `conda` in the *current* terminal session.
For a permanent setup, run `"$HOME/miniforge3/bin/conda" init bash` (or `zsh`) and open a new shell.

Verify:

```bash
conda --version
```

### 2) Create Python environment

Primary (conda):

```bash
conda env create -f environment.yml
conda activate bunching
```

To use a different environment name:

```bash
conda env create -f environment.yml -n myenv
conda activate myenv
```

If the env already exists:

```bash
conda env update -f environment.yml --prune
conda activate bunching
```

Verify Python dependencies:

```bash
python -c "import numpy,pandas,scipy,matplotlib,pyreadstat,KDEpy,tomli; print('python ok')"
```

Secondary fallback (venv only):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3) Install Julia

Recommended (Linux/macOS): `juliaup`

```bash
curl -fsSL https://install.julialang.org | sh
```

To match the repo as closely as possible (Manifest was generated with Julia 1.10.4):

```bash
juliaup add 1.10.4
juliaup default 1.10.4
```

Open a new shell, then verify:

```bash
julia --version
```

### 4) Initialize Julia local project

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
julia --project=. -e 'pushfirst!(LOAD_PATH, joinpath(pwd(),"src")); using NumericTaxation; println("julia ok")'
```

### 5) Optional: commercial solvers (Gurobi / MOSEK)

By default, this repo runs with the open-source HiGHS solver (`solver = "highs"`), so you can reproduce smoke tests without any commercial licenses.

If you want to run with a commercial solver, you must:
1. Install the solver on your machine and set up its license.
2. Add the corresponding Julia package to this project environment.

Gurobi:

```bash
julia --project=. -e 'using Pkg; Pkg.add("Gurobi"); Pkg.build("Gurobi")'
```

MOSEK:

```bash
julia --project=. -e 'using Pkg; Pkg.add("Mosek"); Pkg.build("Mosek")'
```

These steps will update your local `Project.toml`/`Manifest.toml`, which is expected for optional solver support.

### 6) Optional one-command setup scripts

```bash
./scripts/setup_python_env.sh
julia --project=. scripts/setup_julia_env.jl
# or:
./scripts/setup_envs.sh
```

### 7) Step-by-step end-to-end validation

1. Create and activate conda env (`environment.yml`).
2. Instantiate Julia project (`Project.toml` + `Manifest.toml`).
3. Run frontend smoke benchmark:

```bash
python frontend/cli/run_experiment.py \
  --config frontend/configs/smoke/benchmark2d_uniform_n20_highs_quick.toml \
  --force
```

4. Run dated benchmark smoke:

```bash
julia --project=. scripts/cli/run_benchmark_experiments.jl \
  --config configs/experiments/benchmark_smoke_n20_highs_quick.toml \
  --force
```

5. Run plotting smoke test:

```bash
python frontend/plot/plot_figure6_from_solution.py \
  tutorials/runs/smoke_benchmark2d_uniform_n20_highs_quick/solutions/solver/solver_uniform_gamma0_N20.jld2 \
  --output-dir figures/paper \
  --prefix smoke_figure6_n20_quick \
  --no-pdf --no-show --julia-project .
```

Expected artifacts:
- `tutorials/runs/smoke_benchmark2d_uniform_n20_highs_quick/...`
- `tutorials/runs/YYYYMMDD/benchmark_smoke_n20_highs_quick/...`
- `figures/paper/smoke_figure6_n20_quick_*.png`

## Solver support

- `highs`: portable default for smoke/repro checks.
- `gurobi` / `mosek`: optional canonical runs (require installing the solver + adding the Julia package; see above).
- `highs` cannot be used with `psd = true` in 2D benchmark CLIs (enforced by validation).

## Running Experiments (Frontend TOML Configs)

This repo’s recommended workflow is:

1. Pick or copy a single TOML config file.
2. Run it once to compute a **solution file** (`.jld2`).
3. Plot later using separate scripts under `frontend/plot/`.

You do **not** need to know Julia to run experiments. The main entrypoint is a small Python “dispatcher” that calls Julia for you.

### Mental model (what happens when you run a config)

- A TOML file describes **one experiment run**.
- You run: `python frontend/cli/run_experiment.py --config <config.toml>`
- The Python script reads `[experiment].mode` and launches the matching Julia runner:
  - `mode = "2d"` → `frontend/cli/run_2d_experiment.jl`
  - `mode = "pushforward1d"` → `frontend/cli/run_1d_pushforward.jl`
- The runner creates a run folder under:
  - `tutorials/runs/<experiment_id>/` (frontend single-run layout, no date folder)

Inside that run folder you will typically find:
- `config.toml`: exact config used (copied into the run folder)
- `inputs.json`: resolved inputs + metadata (hashes, flags, etc.)
- `solutions/`: solver outputs (`.jld2`)
- `metrics/summary.csv`: one-row summary including the `output_solution` path
- `logs/`: solver logs
- `plots/`: optional diagnostic figures (not paper figures)

### The one command you usually run

```bash
python frontend/cli/run_experiment.py --config frontend/configs/smoke/benchmark2d_uniform_n20_highs_quick.toml
```

Useful options (safe for beginners):
- `--run-suffix _trial1`: appends to `[experiment].id` so you don’t overwrite an old run
- `--force`: allows rerunning into an existing run directory
- `--julia-cmd /path/to/julia`: if `julia` is not on your PATH
- `--dry-run`: prints the Julia command without running it

### How to find your solution file

After a run finishes, open:
- `tutorials/runs/<experiment_id>/metrics/summary.csv`

Look for `output_solution`. That is the `.jld2` file to use for plotting scripts.

### TOML primer (you don’t need to be a programmer)

- A section looks like `[solver]` or `[input]`.
- A key looks like `grid_size = 50`.
- Strings are in quotes: `distribution = "empirical"`.
- Lists use brackets: `pc_bounds = [0.5, 1.0]`.
- Booleans are `true`/`false`.
- Comments start with `#`.

This repo uses two special strings in configs:
- `"none"`: disable an optional constraint (e.g. `outside_option = "none"`).
- `"auto"`: let the code choose a value (used in 1D pushforward for grid min/max).

### Plotting is separate (compute-only runs)

The experiment runners can optionally write **diagnostic** plots under the run folder. These are not the paper figures.

If you want “compute solution only”, set:

```toml
[plots]
enabled = false
```

Then use the separate plotting scripts under `frontend/plot/` to generate figures from a `.jld2` solution.

Example (Figure-6-style panels from a 2D solution):

```bash
python frontend/plot/plot_figure6_from_solution.py \
  tutorials/runs/<experiment_id>/solutions/solver/<solver_file>.jld2 \
  --output-dir figures/paper \
  --prefix my_figure6 \
  --no-pdf --no-show --julia-project .
```

### Config reference: 2D benchmark (`[experiment].mode = "2d"`)

Start from:
- `frontend/configs/benchmark2d_single.toml` (template)
- `frontend/configs/smoke/benchmark2d_uniform_n20_highs_quick.toml` (fast smoke test)

Minimum skeleton:

```toml
[experiment]
mode = "2d"
id = "my_2d_run"
description = "What this run is for."

[paths]
runs_root = "tutorials/runs"

[input]
distribution = "uniform"   # uniform | empirical
grid_size = 50             # N (grid is N x N)
pc_bounds = [0.5, 1.0]     # required for uniform
pm_bounds = [0.5, 1.0]     # required for uniform
npz_path = ""              # required for empirical (path to NPZ)
use_z = true               # only used for empirical

[model]
gamma = 0.0
zeta = 0.7142857142857143
outside_option = "none"
promise_level = 0.0
c_lower = "none"

[solver]
solver = "highs"           # highs | gurobi | mosek
psd = false                # highs does NOT support psd=true
enforce_ic = false
reuse_solution = true

schedule_init_error = 0.8
schedule_final_error = 1e-8
schedule_rate = 0.25

schedule_update_ic = false
schedule_ic_update_threshold = 0.0
schedule_new_ic_threshold = 1e18
schedule_old_ic_threshold = 1e18
schedule_num_points_multiplier = 2

x_prior_ub = 100.0
x_lower_bound = 1e-7
c_prior_ub = 1000.0

[plots]
enabled = false
dpi = 300
```

#### `[input]` (where the type distribution comes from)

- `distribution`:
  - `"uniform"`: creates an N×N uniform grid between `pc_bounds` and `pm_bounds`.
  - `"empirical"`: loads an N×N grid from a `.npz` file.
- `grid_size`: N (bigger N is much slower).
- `pc_bounds`, `pm_bounds`: only used for uniform.
- `npz_path`: required for empirical. Use the included small NPZ files for reproducibility, e.g.:
  - `data/price_grid_with_z_N20.npz`, `data/price_grid_with_z_N50.npz`, `data/price_grid_with_z_N100.npz`, `data/price_grid_with_z_N200.npz`
- `use_z` (empirical only):
  - `true`: uses productivity heterogeneity if the NPZ contains `z_vals` and `z_dist`.
  - `false`: forces productivity to 1 (simpler, often faster).

#### `[model]` (economic parameters / constraints)

- `gamma`: consumption curvature parameter. Common:
  - `0.0` (linear utility)
  - `1.0` (log utility)
- `zeta`: effort curvature exponent (default corresponds to `rho_effort = 2.8` via `zeta = 2/rho_effort`).
- `outside_option`:
  - `"none"` disables the outside option constraint.
  - a number like `0.0` enables a lower bound on utility.
- `promise_level`:
  - `0.0` is an active promise-keeping constraint.
  - `"none"` disables it.
- `c_lower`:
  - `"none"` disables a hard consumption floor.
  - a number like `1e-6` enforces a minimum level.

#### `[solver]` (how the algorithm solves)

- `solver`:
  - `"highs"`: open-source, portable (recommended for smoke tests).
  - `"gurobi"` / `"mosek"`: commercial solvers (license required).
- `psd`:
  - `true`: uses PSD constraints for IC enforcement (can be slower, requires gurobi/mosek).
  - `false`: uses a discrete IC representation (optional).
  - `psd=true` is rejected when `solver="highs"`.
- `enforce_ic` (only relevant when `psd=false`):
  - `false`: the CLI clears IC constraints for a fast “no-IC” solve.
  - `true`: keep IC constraints in the model.
- `reuse_solution`:
  - `true`: if the exact output file already exists, reuse it (unless you pass `--force`).
  - `false`: always recompute.
- Schedule parameters (`schedule_*`): control an internal approximation/refinement schedule.
  - Smaller `schedule_final_error` usually means more work/time.
  - For a one-step “smoke” run, set `schedule_final_error = schedule_init_error`.
- Bounds:
  - `x_prior_ub`, `c_prior_ub`: upper bounds for effort/consumption decision variables.
  - `x_lower_bound`: small positive floor to avoid numerical issues at zero.
- Advanced overrides (optional):
  - `x_node_points`, `c_node_points`: override initial approximation grid points (tuning).
- Smoke-only runtime cap (optional):
  - `max_attempts_per_step` + `allow_nonproper_stop = true` can cap runtime for portability checks.
  - Do not use these for final/canonical runs.

#### Example: empirical 2D run using included NPZ (compute-only)

Copy `frontend/configs/benchmark2d_single.toml` and change:

```toml
[experiment]
id = "benchmark2d_empirical_n20_g0"

[input]
distribution = "empirical"
grid_size = 20
npz_path = "data/price_grid_with_z_N20.npz"
use_z = false

[solver]
solver = "highs"
psd = false
enforce_ic = false

[plots]
enabled = false
```

Run:

```bash
cp frontend/configs/benchmark2d_single.toml frontend/configs/benchmark2d_empirical_n20_g0.toml
python frontend/cli/run_experiment.py --config frontend/configs/benchmark2d_empirical_n20_g0.toml --force
```

### Config reference: 2D→1D pushforward (`[experiment].mode = "pushforward1d"`)

This mode is a two-stage pipeline:

1. **Prepare** (`run_prepare=true`): load a 2D distribution and compute a 1D “effective price” grid `p` + a 1D KDE density `pi(p)`. Writes `solutions/inputs/inputs_1d.jld2`.
2. **Solve** (`run_solve=true`): load those 1D inputs and solve the 1D model. Writes `solutions/solver/solver_1d.jld2`.

Start from:
- `frontend/configs/pushforward1d_single.toml`

Minimum skeleton:

```toml
[experiment]
mode = "pushforward1d"
id = "my_pushforward1d_run"
description = "2D→1D pushforward and optional 1D solve."
run_prepare = true
run_solve = true

[paths]
runs_root = "tutorials/runs"

[input]
distribution = "empirical"     # uniform | empirical
input_mode = "grid"            # grid | samples
grid_size = 100                # required for grid mode
npz_path = "data/price_grid_with_z_N100.npz"
use_z = true
samples_path = ""              # required for samples mode
pc_bounds = [0.5, 1.0]         # uniform grid mode only
pm_bounds = [0.5, 1.0]
normalize_pi_2d = true
normalize_weights = true
inputs_1d_path = ""            # optional override; otherwise defaults to solutions/inputs/inputs_1d.jld2

[pushforward]
rho = 2.8
grid_M = 20000
grid_min = "auto"
grid_max = "auto"

[kde]
bandwidth = 0.01
normalize_pi = "none"          # none | sum | integral

[model]
gamma = 0.0
zeta = 0.7142857142857143
U_bar = 0.0
U = "none"
c_prior_ub = 500.0
x_prior_ub = 500.0

[solver]
solver = "highs"
schedule_init_error = 0.8
schedule_final_error = 1e-7
schedule_rate = 0.25

[plots]
enabled = false
dpi = 300
```

Key things beginners should know:
- `input_mode = "grid"` is the easiest: it reads `pc`, `pm`, `Pi` from `npz_path`.
- `input_mode = "samples"` is for a separate NPZ with raw samples (advanced).
- For uniform grid mode, `use_z=true` is not supported (the runner errors).
- `normalize_pi_2d` makes sure the 2D weights sum to 1 before pushforward.
- `normalize_pi` controls how the 1D KDE output is normalized:
  - `"none"`: keep KDE output as-is
  - `"sum"`: force `sum(pi) = 1` on the discrete grid
  - `"integral"`: force `sum(pi) * Δp = 1` (treats `pi` as a density on an evenly-spaced grid)

#### Example: pushforward-only (prepare 1D inputs, skip 1D solve)

```toml
[experiment]
run_prepare = true
run_solve = false

[plots]
enabled = false
```

Run:

```bash
python frontend/cli/run_experiment.py --config frontend/configs/pushforward1d_single.toml --force
```

### Advanced runners (optional)

- The batch benchmark runner `scripts/cli/run_benchmark_experiments.jl` uses `configs/experiments/*.toml` and can run multiple cases in one go (dated output folders: `tutorials/runs/YYYYMMDD/<id>/`).
- See: `docs/benchmark.md` and `scripts/cli/README.md`.

## Data regeneration (requires raw ACS input)

```bash
python scripts/cli/price_grid_cli.py --help
python scripts/cli/z_grid_cli.py --help
python scripts/cli/run_data_experiments.py --help
```

## Reproducibility checklist

1. Python dependencies install from `requirements.txt` or `environment.yml`.
2. Julia dependencies instantiate from `Project.toml` + `Manifest.toml`.
3. Fast frontend smoke run completes with `solver = "highs"`.
4. At least one plotting script reads a produced `.jld2` and writes figure outputs.
5. Commands are runnable on non-HPC environments without editing source files.

## Troubleshooting

- `FileNotFoundError: julia` from Python CLIs:
  - Ensure Julia is installed and on `PATH`, or pass `--julia-cmd /path/to/julia` where available.
- `The active manifest file has dependencies that were resolved with a different julia version`:
  - You are running the wrong Julia version. Install and use Julia 1.10.x (recommended: 1.10.4).
- `FileIO → HTTPExt` during Julia precompile:
  - This can appear as a non-fatal extension precompile warning; if commands finish and `using NumericTaxation` works, setup is still valid.
- `Gurobi/Mosek` unavailable (or errors when selecting `solver = "gurobi"` / `solver = "mosek"`):
  - Use configs with `solver = "highs"` for reproducibility checks, or follow the optional solver install steps above.
- Missing raw data file:
  - Use included NPZ files for smoke runs; only full data regeneration requires ACS `.dta`.
