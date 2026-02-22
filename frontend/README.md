# Frontend Layer

This folder contains the simplified user-facing interface for experiments.

## Structure

- `cli/` - frontend experiment CLIs
- `plot/` - plotting scripts
- `configs/` - single-experiment TOML templates
- `lib/` - shared frontend helpers (reserved)

## One-command interface

Use the thin dispatcher:

```bash
python frontend/cli/run_experiment.py --config <frontend_config.toml>
```

Supported frontend modes:

- `mode = "2d"` -> `frontend/cli/run_2d_experiment.jl`
- `mode = "pushforward1d"` -> `frontend/cli/run_1d_pushforward.jl`

## Output layout

Runs are written to:

```text
tutorials/runs/<experiment_id>/
```

(no `YYYYMMDD` segment in the frontend layer)

## Single-experiment policy

Frontend TOMLs are intentionally single-run only:

- one `gamma`
- one distribution choice (`uniform` or `empirical`) per run
- one bandwidth per run

For multiple variants, duplicate the config and run separately.
