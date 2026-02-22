#!/usr/bin/env python3
"""
CLI wrapper for generating z (firm productivity) grids into the new layout.
"""

import argparse
from pathlib import Path
import sys


def _root_dir() -> Path:
    return Path(__file__).resolve().parents[2]


def _add_data_path() -> Path:
    root = _root_dir()
    data_dir = root / "data"
    sys.path.insert(0, str(data_dir))
    return data_dir


def _format_float(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def _default_output_name(grid_size: int, bandwidth: float, lower_q: float, upper_q: float) -> str:
    return (
        f"z_grid_M{grid_size}_"
        f"bw{_format_float(bandwidth, 3)}_q{_format_float(lower_q, 2)}_{_format_float(upper_q, 2)}.npz"
    )


def main() -> int:
    data_dir = _add_data_path()
    from z_kde_module import ZKDEConfig, run_kde_experiment

    parser = argparse.ArgumentParser(
        description="Generate z (firm productivity) distribution grids."
    )
    parser.add_argument(
        "--data-file",
        type=str,
        default=str(data_dir / "acs_individual_5pct_tau030_eta11.dta"),
        help="Input .dta file (default: data/acs_individual_5pct_tau030_eta11.dta)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output NPZ file (default: data/processed/z_grid_*.npz)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(_root_dir() / "data" / "processed"),
        help="Directory for auto-named outputs (default: data/processed)",
    )
    parser.add_argument(
        "--bandwidth",
        type=float,
        default=0.01,
        help="Bandwidth for z KDE (default: 0.01)",
    )
    parser.add_argument(
        "--grid-size",
        "-M",
        type=int,
        default=10000,
        help="Grid size M (default: 10000)",
    )
    parser.add_argument(
        "--lower-quantile",
        type=float,
        default=0.01,
        help="Lower quantile for clamping (default: 0.01)",
    )
    parser.add_argument(
        "--upper-quantile",
        type=float,
        default=0.99,
        help="Upper quantile for clamping (default: 0.99)",
    )
    parser.add_argument(
        "--resampling",
        action="store_true",
        help="Use weighted resampling (default: full dataset)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=100000,
        help="Max samples when resampling (default: 100000)",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=str(_root_dir() / "data" / "cache" / "z"),
        help="Cache directory (default: data/cache/z)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force recomputation (ignore cache)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress verbose output",
    )

    args = parser.parse_args()

    data_file = Path(args.data_file)
    if not data_file.is_absolute():
        data_file = (_root_dir() / data_file).resolve()
    if not data_file.exists():
        print(f"Error: data file not found: {data_file}")
        return 1

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.output:
        output_file = Path(args.output)
    else:
        output_name = _default_output_name(
            args.grid_size, args.bandwidth, args.lower_quantile, args.upper_quantile
        )
        output_file = output_dir / output_name

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    config = ZKDEConfig(
        bandwidth=args.bandwidth,
        grid_size=args.grid_size,
        lower_quantile=args.lower_quantile,
        upper_quantile=args.upper_quantile,
        use_resampling=args.resampling,
        max_samples=args.max_samples,
        verbose=not args.quiet,
    )

    result = run_kde_experiment(
        str(data_file),
        config,
        cache_dir=cache_dir,
        force_recompute=args.force,
    )

    result.save(output_file)
    print(f"Saved z grid to: {output_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
