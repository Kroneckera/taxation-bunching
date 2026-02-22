#!/usr/bin/env python3
"""
Thin frontend dispatcher for unified Julia experiment CLIs.

Supported modes:
- `2d` -> frontend/cli/run_2d_experiment.jl
- `pushforward1d` -> frontend/cli/run_1d_pushforward.jl

Usage examples:
  python frontend/cli/run_experiment.py --config frontend/configs/benchmark2d_single.toml

  python frontend/cli/run_experiment.py --config frontend/configs/pushforward1d_single.toml
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict


def root_dir() -> Path:
    return Path(__file__).resolve().parents[2]


def load_toml(path: Path) -> Dict[str, Any]:
    try:
        import tomllib  # Python 3.11+
    except ModuleNotFoundError:  # pragma: no cover
        import tomli as tomllib  # type: ignore

    with path.open("rb") as f:
        return tomllib.load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dispatch a frontend experiment config to the matching Julia CLI.")
    parser.add_argument("--config", required=True, help="Path to frontend TOML config")
    parser.add_argument("--run-suffix", default="", help="Optional suffix appended to experiment id")
    parser.add_argument("--force", action="store_true", help="Allow writing into an existing run directory")
    parser.add_argument("--julia-cmd", default="julia", help="Julia executable (default: julia)")
    parser.add_argument("--dry-run", action="store_true", help="Print command only")
    return parser.parse_args()


def resolve_mode(config: Dict[str, Any]) -> str:
    exp = dict(config.get("experiment", {}))
    mode = str(exp.get("mode", "")).strip().lower()
    if mode not in {"2d", "pushforward1d"}:
        raise ValueError("[experiment].mode must be either '2d' or 'pushforward1d'")
    return mode


def main() -> int:
    args = parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (root_dir() / cfg_path).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")

    cfg = load_toml(cfg_path)
    mode = resolve_mode(cfg)

    if mode == "2d":
        script = root_dir() / "frontend" / "cli" / "run_2d_experiment.jl"
    else:
        script = root_dir() / "frontend" / "cli" / "run_1d_pushforward.jl"

    cmd = [args.julia_cmd, "--project=.", str(script), "--config", str(cfg_path)]
    if args.run_suffix:
        cmd.extend(["--run-suffix", args.run_suffix])
    if args.force:
        cmd.append("--force")

    if args.dry_run:
        print(" ".join(cmd))
        return 0

    result = subprocess.run(cmd, cwd=str(root_dir()), check=False)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
