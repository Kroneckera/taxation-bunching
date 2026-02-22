#!/usr/bin/env python3
"""
CLI wrapper for generating price grids into the project layout.

This is the preferred entrypoint for data generation and supports either:
1. CLI flags, or
2. TOML config files under frontend/configs/data/.

Examples:
  # Generate from config
  python scripts/cli/price_grid_cli.py --config frontend/configs/data/price_grid_with_z_n100.toml

  # Generate with direct flags
  python scripts/cli/price_grid_cli.py --grid-size 100 --with-z --output data/price_grid_with_z_N100.npz
"""

import argparse
from pathlib import Path
import sys
from typing import List, Tuple, Union


def _root_dir() -> Path:
    return Path(__file__).resolve().parents[2]


def _add_data_path() -> Path:
    root = _root_dir()
    data_dir = root / "data"
    sys.path.insert(0, str(data_dir))
    return data_dir


def _format_float(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def _default_output_name(
    grid_size: int,
    bandwidth: str,
    lower_q: float,
    upper_q: float,
    with_z: bool,
) -> str:
    prefix = "price_grid_with_z" if with_z else "price_grid"
    return (
        f"{prefix}_N{grid_size}_"
        f"bw{bandwidth}_q{_format_float(lower_q, 2)}_{_format_float(upper_q, 2)}.npz"
    )


def _parse_bandwidth(values: List[float]) -> Union[float, Tuple[float, float]]:
    if len(values) == 1:
        return values[0]
    if len(values) == 2:
        return (values[0], values[1])
    raise ValueError("Bandwidth must be 1 value (isotropic) or 2 values (anisotropic).")


def main() -> int:
    data_dir = _add_data_path()
    from generate_price_grid import generate_price_grid
    from price_grid_config import load_price_grid_config

    parser = argparse.ArgumentParser(
        description="Generate Julia-compatible 2D price grids (preferred CLI)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional TOML config (recommended; see frontend/configs/data/*.toml)",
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
        help="Output NPZ file (default: data/processed/price_grid_*.npz)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(_root_dir() / "data" / "processed"),
        help="Directory for auto-named outputs (default: data/processed)",
    )
    parser.add_argument(
        "--bandwidth",
        "-b",
        type=float,
        nargs="+",
        default=[0.03],
        help="Bandwidth (default: 0.03). Pass two values for anisotropic.",
    )
    parser.add_argument(
        "--grid-size",
        "-N",
        type=int,
        default=50,
        help="Grid size N (creates N×N grid, default: 50)",
    )
    parser.add_argument(
        "--lower-quantile",
        type=float,
        default=0.05,
        help="Lower quantile for clamping (default: 0.05)",
    )
    parser.add_argument(
        "--upper-quantile",
        type=float,
        default=1.0,
        help="Upper quantile for clamping (default: 1.0)",
    )
    parser.add_argument(
        "--rho",
        type=float,
        default=2.8,
        help="CES transformation parameter (default: 2.8)",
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
        default=str(_root_dir() / "data" / "cache" / "price_grid"),
        help="Cache directory (default: data/cache/price_grid)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force recomputation (ignore cache)",
    )
    parser.add_argument(
        "--with-z",
        action="store_true",
        help="Also compute z distribution using the same data file",
    )
    parser.add_argument(
        "--z-file",
        type=str,
        default=None,
        help="Path to .dta file with z_firm_v (optional)",
    )
    parser.add_argument(
        "--z-grid-size",
        type=int,
        default=10000,
        help="Grid size for z distribution (default: 10000)",
    )
    parser.add_argument(
        "--z-bandwidth",
        type=float,
        default=0.01,
        help="Bandwidth for z KDE (default: 0.01)",
    )
    parser.add_argument(
        "--z-lower-quantile",
        type=float,
        default=0.01,
        help="Lower quantile for z clamping (default: 0.01)",
    )
    parser.add_argument(
        "--z-upper-quantile",
        type=float,
        default=0.99,
        help="Upper quantile for z clamping (default: 0.99)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress verbose output",
    )

    args = parser.parse_args()

    if args.config:
        cfg = load_price_grid_config(args.config, root_dir=_root_dir())

        # Optional CLI overrides in config mode.
        if args.output:
            cfg["output_file"] = str((_root_dir() / args.output).resolve()) if not Path(args.output).is_absolute() else args.output
        if args.force:
            cfg["force_recompute"] = True
        if args.quiet:
            cfg["verbose"] = False

        output_path = Path(cfg["output_file"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Path(cfg["cache_dir"]).mkdir(parents=True, exist_ok=True)

        generate_price_grid(
            data_file=cfg["data_file"],
            output_file=cfg["output_file"],
            bandwidth=cfg["bandwidth"],
            grid_size=cfg["grid_size"],
            lower_quantile=cfg["lower_quantile"],
            upper_quantile=cfg["upper_quantile"],
            rho=cfg["rho"],
            use_resampling=cfg["use_resampling"],
            max_samples=cfg["max_samples"],
            cache_dir=cfg["cache_dir"],
            force_recompute=cfg["force_recompute"],
            z_file=cfg["z_file"],
            z_grid_size=cfg["z_grid_size"],
            z_bandwidth=cfg["z_bandwidth"],
            z_lower_quantile=cfg["z_lower_quantile"],
            z_upper_quantile=cfg["z_upper_quantile"],
            verbose=cfg["verbose"],
        )

        print(f"Saved grid to: {output_path}")
        return 0

    bandwidth = _parse_bandwidth(args.bandwidth)
    bandwidth_label = (
        _format_float(bandwidth, 3)
        if isinstance(bandwidth, float)
        else f"{_format_float(bandwidth[0], 3)}-{_format_float(bandwidth[1], 3)}"
    )

    data_file = Path(args.data_file)
    if not data_file.is_absolute():
        data_file = (_root_dir() / data_file).resolve()
    if not data_file.exists():
        print(f"Error: data file not found: {data_file}")
        return 1

    z_file = args.z_file
    if args.with_z and z_file is None:
        z_file = str(data_file)
    if z_file is not None:
        z_path = Path(z_file)
        if not z_path.is_absolute():
            z_path = (_root_dir() / z_path).resolve()
        if not z_path.exists():
            print(f"Error: z file not found: {z_path}")
            return 1
        z_file = str(z_path)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.output:
        output_file = Path(args.output)
    else:
        output_name = _default_output_name(
            args.grid_size,
            bandwidth_label,
            args.lower_quantile,
            args.upper_quantile,
            with_z=z_file is not None,
        )
        output_file = output_dir / output_name

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    generate_price_grid(
        data_file=str(data_file),
        output_file=output_file,
        bandwidth=bandwidth,
        grid_size=args.grid_size,
        lower_quantile=args.lower_quantile,
        upper_quantile=args.upper_quantile,
        rho=args.rho,
        use_resampling=args.resampling,
        max_samples=args.max_samples,
        cache_dir=cache_dir,
        force_recompute=args.force,
        z_file=z_file,
        z_grid_size=args.z_grid_size,
        z_bandwidth=args.z_bandwidth,
        z_lower_quantile=args.z_lower_quantile,
        z_upper_quantile=args.z_upper_quantile,
        verbose=not args.quiet,
    )

    print(f"Saved grid to: {output_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
