#!/usr/bin/env python3
"""
Price Distribution Grid Generation Module

Generates Julia-compatible NPZ files containing 2D price distributions (Pi, pc, pm)
computed using KDEpy.FFTKDE on ability data with CES transformation.

This module provides a high-level interface for creating price grids that can be
directly loaded into Julia taxation models using load_kde_data.jl.

Features:
- Full dataset KDE using FFTKDE (~0.3s for 15.6M samples)
- Julia-compatible NPZ output format
- Automatic normalization and validation
- CES transformation: p = κ * a^(-ρ)
- Quantile-based data clamping

Author: Claude Code
Date: 2025-10-26
"""

import sys
from pathlib import Path
from typing import Union, Optional
import argparse

import numpy as np

# Import from price_kde_module
sys.path.insert(0, str(Path(__file__).parent))
from price_kde_module import PriceKDEConfig, PriceKDEResult, run_price_kde_experiment


def save_julia_format(
    result: PriceKDEResult,
    output_file: Union[str, Path],
    z_vals: Optional[np.ndarray] = None,
    z_dist: Optional[np.ndarray] = None,
    verbose: bool = True
) -> None:
    """
    Save PriceKDEResult to Julia-compatible NPZ format.

    The output format matches the structure expected by load_kde_data.jl:
    - Pi: (N, N) probability density matrix (normalized to sum to 1)
    - pc: (N,) cognitive price grid
    - pm: (N,) manual price grid
    - N: grid size (int)
    - rho: CES parameter
    - bandwidth: bandwidth used (float or tuple)
    - quantile_lower: lower quantile threshold
    - quantile_upper: upper quantile threshold
    - n_samples: number of data samples used
    - z_vals: (M,) firm productivity grid (optional)
    - z_dist: (M,) firm productivity distribution (optional)

    Parameters
    ----------
    result : PriceKDEResult
        KDE result from run_price_kde_experiment
    output_file : str or Path
        Output NPZ file path
    z_vals : np.ndarray, optional
        Firm productivity grid points
    z_dist : np.ndarray, optional
        Firm productivity distribution (normalized to sum to 1)
    verbose : bool
        Print progress messages

    Examples
    --------
    >>> config = PriceKDEConfig(bandwidth=0.03, grid_size=50)
    >>> result = run_price_kde_experiment('data.dta', config)
    >>> save_julia_format(result, 'price_grid.npz')
    """
    output_file = Path(output_file)

    # Extract data
    Pi = result.price_density
    pc = result.p_cognitive
    pm = result.p_manual
    N = result.config.grid_size

    # Ensure normalization
    Pi_sum = np.sum(Pi)
    if abs(Pi_sum - 1.0) > 1e-6:
        if verbose:
            print(f"  Renormalizing Pi: current sum = {Pi_sum:.10f}")
        Pi = Pi / Pi_sum

    # Handle bandwidth (could be tuple for anisotropic)
    if result.config.isotropic:
        bandwidth_value = result.config.bandwidth[0]
    else:
        bandwidth_value = result.config.bandwidth

    # Create output dictionary
    data = {
        'Pi': Pi,
        'pc': pc,
        'pm': pm,
        'N': N,
        'rho': result.config.rho,
        'bandwidth': bandwidth_value,
        'quantile_lower': result.config.lower_quantile,
        'quantile_upper': result.config.upper_quantile,
        'n_samples': result.data_stats['n_samples']
    }

    # Add z distribution if provided
    if z_vals is not None and z_dist is not None:
        # Validate z distribution
        if len(z_vals) != len(z_dist):
            raise ValueError(f"z_vals and z_dist must have same length: {len(z_vals)} != {len(z_dist)}")

        # Check normalization
        z_integral = np.trapz(z_dist, z_vals)
        if abs(z_integral - 1.0) > 1e-4:
            if verbose:
                print(f"  Warning: z_dist integral = {z_integral:.10f}, renormalizing...")
            z_dist = z_dist / z_integral

        data['z_vals'] = z_vals
        data['z_dist'] = z_dist
        data['M'] = len(z_vals)

    # Validation
    if verbose:
        print(f"\n{'='*80}")
        print("JULIA FORMAT VALIDATION")
        print(f"{'='*80}")
        print(f"  Grid size: {N}×{N}")
        print(f"  Pi shape: {Pi.shape}")
        print(f"  Pi sum: {np.sum(Pi):.10f}")
        print(f"  Pi min: {np.min(Pi):.6e}")
        print(f"  Pi max: {np.max(Pi):.6e}")
        print(f"  pc range: [{np.min(pc):.6f}, {np.max(pc):.6f}]")
        print(f"  pm range: [{np.min(pm):.6f}, {np.max(pm):.6f}]")
        print(f"  Bandwidth: {bandwidth_value}")
        print(f"  Samples: {result.data_stats['n_samples']:,}")

        if 'z_vals' in data:
            print(f"  Z distribution: M={len(z_vals)}")
            print(f"  z range: [{np.min(z_vals):.6f}, {np.max(z_vals):.6f}]")
            print(f"  z mean: {np.average(z_vals, weights=z_dist):.6f}")
            print(f"  z_dist integral: {np.trapz(z_dist, z_vals):.10f}")

        print(f"{'='*80}\n")

    # Check for invalid values
    # Allow tiny negative values due to numerical precision (< 1e-12)
    min_val = np.min(Pi)
    if min_val < -1e-12:
        raise ValueError(f"Pi contains significantly negative values: min = {min_val}")
    elif min_val < 0:
        # Clip tiny negative values to zero
        if verbose:
            print(f"  Clipping tiny negative values (min = {min_val:.2e}) to zero")
        Pi = np.maximum(Pi, 0)
        # Renormalize after clipping
        Pi = Pi / np.sum(Pi)

    if np.any(np.isnan(Pi)) or np.any(np.isinf(Pi)):
        raise ValueError("Pi contains NaN or Inf values")
    if abs(np.sum(Pi) - 1.0) > 1e-4:
        raise ValueError(f"Pi sum is {np.sum(Pi)}, expected 1.0")

    # Update data dictionary after potential clipping
    data['Pi'] = Pi

    # Save
    np.savez(output_file, **data)

    if verbose:
        print(f"✓ Saved Julia-compatible grid to: {output_file}")
        print(f"  File size: {output_file.stat().st_size / 1024:.1f} KB\n")


def generate_price_grid(
    data_file: Union[str, Path],
    output_file: Union[str, Path],
    bandwidth: Union[float, tuple] = 0.03,
    grid_size: int = 50,
    lower_quantile: float = 0.05,
    upper_quantile: float = 0.95,
    rho: float = 2.8,
    use_resampling: bool = False,
    max_samples: int = 100000,
    cache_dir: Optional[Union[str, Path]] = None,
    force_recompute: bool = False,
    z_file: Optional[Union[str, Path]] = None,
    z_grid_size: int = 10000,
    z_bandwidth: float = 0.01,
    z_lower_quantile: float = 0.01,
    z_upper_quantile: float = 0.99,
    verbose: bool = True
) -> PriceKDEResult:
    """
    Generate a Julia-compatible price grid from ability data.

    This is the main high-level function for creating price grids.
    It handles the complete pipeline:
    1. Load ability data
    2. Apply CES transformation
    3. Compute 2D KDE using FFTKDE
    4. Optionally compute/load z (firm productivity) distribution
    5. Save to Julia-compatible NPZ format

    Parameters
    ----------
    data_file : str or Path
        Path to input .dta file with ability data
    output_file : str or Path
        Path for output .npz file (Julia format)
    bandwidth : float or tuple
        KDE bandwidth (isotropic if float, anisotropic if tuple)
    grid_size : int
        Number of grid points per dimension (N×N grid)
    lower_quantile : float
        Lower quantile for data clamping (default: 5%)
    upper_quantile : float
        Upper quantile for data clamping (default: 95%)
    rho : float
        CES transformation parameter (default: 2.8)
    use_resampling : bool
        Use weighted resampling instead of full dataset
    max_samples : int
        Maximum samples when resampling
    cache_dir : str or Path, optional
        Directory for caching intermediate KDE results
    force_recompute : bool
        Ignore cache and recompute
    z_file : str or Path, optional
        Path to .dta file with z_firm_v data (if None, no z distribution)
    z_grid_size : int
        Grid size for z distribution (default: 10000)
    z_bandwidth : float
        Bandwidth for z KDE (default: 0.01)
    verbose : bool
        Print progress messages

    Returns
    -------
    result : PriceKDEResult
        KDE result object

    Examples
    --------
    >>> # Generate default grid (Julia default: BW=0.03, 50×50)
    >>> result = generate_price_grid(
    ...     'data/acs_individual_5pct_tau0.dta',
    ...     'data/price_grid_default.npz'
    ... )

    >>> # Generate with z distribution
    >>> result = generate_price_grid(
    ...     'data/acs_individual_5pct_tau0.dta',
    ...     'data/price_grid_with_z.npz',
    ...     z_file='data/acs_individual_5pct_tau0.dta',
    ...     z_grid_size=10000
    ... )
    """
    if verbose:
        print("="*80)
        print("PRICE GRID GENERATION FOR JULIA")
        print("="*80)
        print(f"Input data: {data_file}")
        print(f"Output file: {output_file}")
        if isinstance(bandwidth, (int, float)):
            print(f"Bandwidth: {bandwidth:.4f} (isotropic)")
        else:
            print(f"Bandwidth: ({bandwidth[0]:.4f}, {bandwidth[1]:.4f}) (anisotropic)")
        print(f"Grid size: {grid_size}×{grid_size}")
        print(f"Quantile thresholds: [{lower_quantile:.1%}, {upper_quantile:.1%}]")
        print(f"CES parameter ρ: {rho:.2f}")
        print(f"Mode: {'RESAMPLING' if use_resampling else 'FULL DATASET'}")
        print("="*80 + "\n")

    # Create configuration
    config = PriceKDEConfig(
        bandwidth=bandwidth,
        grid_size=grid_size,
        lower_quantile=lower_quantile,
        upper_quantile=upper_quantile,
        rho=rho,
        use_resampling=use_resampling,
        max_samples=max_samples,
        verbose=verbose
    )

    # Run KDE experiment
    result = run_price_kde_experiment(
        data_file,
        config,
        cache_dir=cache_dir,
        force_recompute=force_recompute
    )

    # Optionally compute z distribution
    z_vals = None
    z_dist = None

    if z_file is not None:
        if verbose:
            print("\n" + "="*80)
            print("COMPUTING Z (FIRM PRODUCTIVITY) DISTRIBUTION")
            print("="*80)
            print(f"Z data file: {z_file}")
            print(f"Z grid size: {z_grid_size}")
            print(f"Z bandwidth: {z_bandwidth}")
            print("="*80 + "\n")

        from z_kde_module import ZKDEConfig, run_kde_experiment

        z_config = ZKDEConfig(
            bandwidth=z_bandwidth,
            grid_size=z_grid_size,
            lower_quantile=z_lower_quantile,
            upper_quantile=z_upper_quantile,
            use_resampling=use_resampling,
            max_samples=max_samples,
            verbose=verbose
        )

        z_cache_dir = Path(cache_dir).parent / "z_cache" if cache_dir else None
        z_result = run_kde_experiment(
            z_file,
            z_config,
            cache_dir=z_cache_dir,
            force_recompute=force_recompute
        )

        z_vals = z_result.z_vals
        z_dist = z_result.z_dist

    # Save to Julia format
    save_julia_format(result, output_file, z_vals=z_vals, z_dist=z_dist, verbose=verbose)

    return result


def main():
    """Command-line interface for price grid generation."""
    parser = argparse.ArgumentParser(
        description='Generate Julia-compatible 2D price grids using FFTKDE',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate default grid (Julia default: BW=0.03, 50×50)
  python data/generate_price_grid.py

  # Generate from TOML config
  python data/generate_price_grid.py --config frontend/configs/data/price_grid_with_z_n100.toml

  # Custom bandwidth
  python data/generate_price_grid.py --bandwidth 0.01 --output price_grid_bw0.01.npz

  # Custom grid size
  python data/generate_price_grid.py --grid-size 100

  # Anisotropic bandwidth (not recommended, use with care)
  python data/generate_price_grid.py --bandwidth 0.02 0.03

  # With resampling (for testing)
  python data/generate_price_grid.py --resampling
"""
    )

    parser.add_argument('--data-file', type=str, default='data/acs_individual_5pct_tau030_eta11.dta',
                       help='Input .dta file (default: data/acs_individual_5pct_tau030_eta11.dta)')
    parser.add_argument('--config', type=str, default=None,
                       help='Optional TOML config (see frontend/configs/data/price_grid_with_z_n*.toml)')
    parser.add_argument('--output', '-o', type=str, default='data/price_grid_default.npz',
                       help='Output .npz file (default: data/price_grid_default.npz)')
    parser.add_argument('--bandwidth', '-b', type=float, nargs='+', default=[0.03],
                       help='Bandwidth (default: 0.03). Pass two values for anisotropic.')
    parser.add_argument('--grid-size', '-N', type=int, default=50,
                       help='Grid size N (creates N×N grid, default: 50)')
    parser.add_argument('--lower-quantile', type=float, default=0.05,
                       help='Lower quantile for clamping (default: 0.05)')
    parser.add_argument('--upper-quantile', type=float, default=1.0,
                       help='Upper quantile for clamping (default: 1.0)')
    parser.add_argument('--rho', type=float, default=2.8,
                       help='CES transformation parameter (default: 2.8)')
    parser.add_argument('--resampling', action='store_true',
                       help='Use weighted resampling (default: full dataset)')
    parser.add_argument('--max-samples', type=int, default=100000,
                       help='Max samples when resampling (default: 100000)')
    parser.add_argument('--cache-dir', type=str, default='data/price_grid_cache',
                       help='Cache directory (default: data/price_grid_cache)')
    parser.add_argument('--force', action='store_true',
                       help='Force recomputation (ignore cache)')
    parser.add_argument('--quiet', action='store_true',
                       help='Suppress verbose output')
    parser.add_argument('--z-file', type=str, default=None,
                       help='Path to .dta file with z_firm_v data (optional)')
    parser.add_argument('--z-grid-size', type=int, default=10000,
                       help='Grid size for z distribution (default: 10000)')
    parser.add_argument('--z-bandwidth', type=float, default=0.01,
                       help='Bandwidth for z KDE (default: 0.01)')
    parser.add_argument('--z-lower-quantile', type=float, default=0.01,
                       help='Lower quantile for z clamping (default: 0.01)')
    parser.add_argument('--z-upper-quantile', type=float, default=0.99,
                       help='Upper quantile for z clamping (default: 0.99)')

    args = parser.parse_args()

    if args.config:
        from price_grid_config import load_price_grid_config

        root_dir = Path(__file__).resolve().parent.parent
        cfg = load_price_grid_config(args.config, root_dir=root_dir)

        # Optional CLI overrides in config mode.
        cfg["force_recompute"] = bool(cfg["force_recompute"]) or args.force
        cfg["verbose"] = bool(cfg["verbose"]) and (not args.quiet)
        if args.output != parser.get_default("output"):
            cfg["output_file"] = args.output

        output_dir = Path(cfg["output_file"]).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        cache_dir = Path(cfg["cache_dir"])
        cache_dir.mkdir(parents=True, exist_ok=True)

        result = generate_price_grid(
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
        output_path = cfg["output_file"]
    else:
        # Handle bandwidth
        if len(args.bandwidth) == 1:
            bandwidth = args.bandwidth[0]
        elif len(args.bandwidth) == 2:
            bandwidth = tuple(args.bandwidth)
        else:
            parser.error("Bandwidth must be either 1 value (isotropic) or 2 values (anisotropic)")

        # Generate grid
        result = generate_price_grid(
            data_file=args.data_file,
            output_file=args.output,
            bandwidth=bandwidth,
            grid_size=args.grid_size,
            lower_quantile=args.lower_quantile,
            upper_quantile=args.upper_quantile,
            rho=args.rho,
            use_resampling=args.resampling,
            max_samples=args.max_samples,
            cache_dir=args.cache_dir if args.cache_dir else None,
            force_recompute=args.force,
            z_file=args.z_file,
            z_grid_size=args.z_grid_size,
            z_bandwidth=args.z_bandwidth,
            z_lower_quantile=args.z_lower_quantile,
            z_upper_quantile=args.z_upper_quantile,
            verbose=not args.quiet
        )
        output_path = args.output

    print("\n" + "="*80)
    print("✓ PRICE GRID GENERATION COMPLETE")
    print("="*80)
    print(f"Julia-compatible grid saved to: {output_path}")
    print(f"Computation time: {result.computation_time:.2f}s")
    print("="*80 + "\n")

    print("To load in Julia:")
    print(f'  include("src/load_kde_data.jl")')
    print(f'  data = load_kde_data("{output_path}")')
    print(f'  Pi, pc, pm = data["Pi"], data["pc"], data["pm"]')
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
