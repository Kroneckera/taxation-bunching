"""
Price Distribution (2D) Kernel Density Estimation Module

This module provides KDE for 2D price distributions (p_cognitive, p_manual)
from ability data with CES transformation.

Features:
- Full dataset weighted KDE
- Resampling mode for speed
- Flexible bandwidth control (isotropic or anisotropic)
- Quantile-based data clamping
- CES transformation: p = κ * a^(-ρ) where κ = 1/(2ρ)
- Result caching and visualization

Author: Claude Code
Date: 2025-10-26
"""

import time
from pathlib import Path
from typing import Tuple, Dict, Optional, Union
import hashlib

import numpy as np
import pandas as pd
from KDEpy import FFTKDE


class PriceKDEConfig:
    """Configuration for 2D price KDE computation.

    Attributes
    ----------
    bandwidth : tuple of float or float
        Bandwidth for (p_cognitive, p_manual).
        If float, uses isotropic bandwidth (same for both dimensions)
        If tuple, uses anisotropic bandwidth (different for each)
    grid_size : int
        Number of grid points per dimension (N×N grid)
    lower_quantile : float
        Lower quantile for data clamping
    upper_quantile : float
        Upper quantile for data clamping
    rho : float
        CES parameter for ability-to-price transformation
    use_resampling : bool
        If True, use weighted resampling
    max_samples : int
        Maximum samples when resampling
    random_seed : int
        Random seed for reproducibility
    verbose : bool
        Print progress messages
    """

    def __init__(
        self,
        bandwidth: Union[float, Tuple[float, float]] = 0.03,
        grid_size: int = 50,
        lower_quantile: float = 0.05,
        upper_quantile: float = 0.95,
        rho: float = 2.8,
        use_resampling: bool = False,
        max_samples: int = 100000,
        random_seed: int = 42,
        verbose: bool = True
    ):
        # Handle bandwidth
        if isinstance(bandwidth, (int, float)):
            self.bandwidth = (float(bandwidth), float(bandwidth))
            self.isotropic = True
        else:
            self.bandwidth = tuple(bandwidth)
            self.isotropic = (bandwidth[0] == bandwidth[1])

        self.grid_size = grid_size
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.rho = rho
        self.use_resampling = use_resampling
        self.max_samples = max_samples
        self.random_seed = random_seed
        self.verbose = verbose

    def __repr__(self):
        bw_str = f"{self.bandwidth[0]:.4f}" if self.isotropic else f"({self.bandwidth[0]:.4f}, {self.bandwidth[1]:.4f})"
        return (f"PriceKDEConfig(bandwidth={bw_str}, "
                f"grid={self.grid_size}×{self.grid_size}, "
                f"quantiles=[{self.lower_quantile:.2f}, {self.upper_quantile:.2f}])")

    def to_dict(self):
        """Convert config to dictionary."""
        return {
            'bandwidth': self.bandwidth,
            'grid_size': self.grid_size,
            'lower_quantile': self.lower_quantile,
            'upper_quantile': self.upper_quantile,
            'rho': self.rho,
            'use_resampling': self.use_resampling,
            'max_samples': self.max_samples,
            'random_seed': self.random_seed
        }

    def get_cache_key(self) -> str:
        """Generate unique cache key."""
        config_str = (f"{self.bandwidth[0]:.10f}_{self.bandwidth[1]:.10f}_{self.grid_size}_"
                     f"{self.lower_quantile:.4f}_{self.upper_quantile:.4f}_"
                     f"{self.rho:.4f}_{self.use_resampling}_{self.max_samples}_{self.random_seed}")
        return hashlib.md5(config_str.encode()).hexdigest()[:16]


class PriceKDEResult:
    """Container for 2D price KDE results.

    Attributes
    ----------
    p_cognitive : np.ndarray
        Grid points for cognitive price dimension
    p_manual : np.ndarray
        Grid points for manual price dimension
    price_density : np.ndarray
        2D probability density (normalized)
    config : PriceKDEConfig
        Configuration used
    stats : dict
        Statistics about the distribution
    computation_time : float
        Computation time (seconds)
    data_stats : dict
        Statistics about raw data
    """

    def __init__(
        self,
        p_cognitive: np.ndarray,
        p_manual: np.ndarray,
        price_density: np.ndarray,
        config: PriceKDEConfig,
        stats: dict,
        computation_time: float,
        data_stats: dict
    ):
        self.p_cognitive = p_cognitive
        self.p_manual = p_manual
        self.price_density = price_density
        self.config = config
        self.stats = stats
        self.computation_time = computation_time
        self.data_stats = data_stats

    def save(self, filepath: Union[str, Path]):
        """Save result to .npz file."""
        filepath = Path(filepath)
        np.savez(
            filepath,
            p_cognitive=self.p_cognitive,
            p_manual=self.p_manual,
            price_density=self.price_density,
            config=self.config.to_dict(),
            stats=self.stats,
            computation_time=self.computation_time,
            data_stats=self.data_stats
        )

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> 'PriceKDEResult':
        """Load result from .npz file."""
        data = np.load(filepath, allow_pickle=True)
        config_dict = data['config'].item()
        config = PriceKDEConfig(**config_dict)

        return cls(
            p_cognitive=data['p_cognitive'],
            p_manual=data['p_manual'],
            price_density=data['price_density'],
            config=config,
            stats=data['stats'].item(),
            computation_time=float(data['computation_time']),
            data_stats=data['data_stats'].item()
        )

    def __repr__(self):
        bw_str = f"{self.config.bandwidth[0]:.4f}" if self.config.isotropic else f"({self.config.bandwidth[0]:.4f}, {self.config.bandwidth[1]:.4f})"
        return (f"PriceKDEResult(bandwidth={bw_str}, "
                f"grid={self.config.grid_size}×{self.config.grid_size}, "
                f"time={self.computation_time:.2f}s)")


def weighted_clamp(values: np.ndarray, weights: np.ndarray, lower_q: float, upper_q: float) -> np.ndarray:
    """Clamp values to weighted quantile bounds (inclusive)."""
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cum_w = np.cumsum(w_sorted)
    total = cum_w[-1]
    lower_idx = np.searchsorted(cum_w, total * lower_q)
    upper_idx = np.searchsorted(cum_w, total * upper_q)
    lo = v_sorted[lower_idx]
    hi = v_sorted[min(upper_idx, len(v_sorted) - 1)]
    return np.clip(values, lo, hi)


def reflect_prices(pc: np.ndarray, pm: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Mirror data across boundaries and corners (matches Utilities.reflect_data in Julia).
    """
    pc_min, pc_max = pc.min(), pc.max()
    pm_min, pm_max = pm.min(), pm.max()

    reflected_pc = np.concatenate([
        pc,
        pc,
        pc,
        2 * pc_min - pc,
        2 * pc_max - pc,
    ])
    reflected_pm = np.concatenate([
        pm,
        2 * pm_min - pm,
        2 * pm_max - pm,
        pm,
        pm,
    ])
    reflected_w = np.concatenate([weights] * 5)

    # Corners
    corner_pc = np.concatenate([
        2 * pc_min - pc,
        2 * pc_min - pc,
        2 * pc_max - pc,
        2 * pc_max - pc,
    ])
    corner_pm = np.concatenate([
        2 * pm_min - pm,
        2 * pm_max - pm,
        2 * pm_min - pm,
        2 * pm_max - pm,
    ])
    corner_w = np.concatenate([weights] * 4)

    return (
        np.concatenate([reflected_pc, corner_pc]),
        np.concatenate([reflected_pm, corner_pm]),
        np.concatenate([reflected_w, corner_w]),
    )


def load_price_data(
    data_file: Union[str, Path],
    rho: float = 2.8,
    lower_quantile: float = 0.05,
    upper_quantile: float = 0.95,
    verbose: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Load ability data and transform to prices with CES.

    Parameters
    ----------
    data_file : str or Path
        Path to .dta file with a_cognitive, a_manual (or a_abstract, a_routine), perwt
    rho : float
        CES parameter (default: 2.8)
    lower_quantile : float
        Lower quantile for clamping
    upper_quantile : float
        Upper quantile for clamping
    verbose : bool
        Print progress

    Returns
    -------
    p_cognitive : np.ndarray
        Cognitive prices
    p_manual : np.ndarray
        Manual prices
    weights : np.ndarray
        Sample weights
    """
    if verbose:
        print(f"\nLoading ability data from {data_file}...")

    start_time = time.time()
    df = pd.read_stata(data_file)

    # Determine column names
    if 'a_cognitive' in df.columns:
        col_cognitive = 'a_cognitive'
        col_manual = 'a_manual'
    elif 'a_abstract' in df.columns:
        col_cognitive = 'a_abstract'
        col_manual = 'a_routine'
    else:
        raise ValueError("Could not find ability columns (a_cognitive/a_manual or a_abstract/a_routine)")

    df = df.dropna(subset=[col_cognitive, col_manual, 'perwt'])

    a_cognitive = df[col_cognitive].values
    a_manual = df[col_manual].values
    weights = df['perwt'].values

    if verbose:
        print(f"  Loaded {len(a_cognitive):,} samples in {time.time() - start_time:.2f}s")
        print(f"  Using columns: {col_cognitive}, {col_manual}")

    # Quantile clamping on abilities (matches Julia Utilities.generate_p_data)
    a_cognitive = weighted_clamp(a_cognitive, weights, lower_quantile, upper_quantile)
    a_manual = weighted_clamp(a_manual, weights, lower_quantile, upper_quantile)

    # CES transformation: p = κ * a^(-ρ) where κ = 1/(2ρ)
    kappa = 1.0 / (2.0 * rho)
    p_cognitive = kappa * (a_cognitive ** (-rho))
    p_manual = kappa * (a_manual ** (-rho))

    if verbose:
        print(f"  Applied CES transformation with ρ={rho:.2f}, κ={kappa:.6f}")

    # Record original bounds before reflection (and implied ability ranges)
    pc_min = float(p_cognitive.min())
    pc_max = float(p_cognitive.max())
    pm_min = float(p_manual.min())
    pm_max = float(p_manual.max())
    alpha_c_min = (kappa / pc_max) ** (1.0 / rho)
    alpha_c_max = (kappa / pc_min) ** (1.0 / rho)
    alpha_m_min = (kappa / pm_max) ** (1.0 / rho)
    alpha_m_max = (kappa / pm_min) ** (1.0 / rho)
    bounds = {
        "pc_min": pc_min,
        "pc_max": pc_max,
        "pm_min": pm_min,
        "pm_max": pm_max,
        "alpha_c_min": alpha_c_min,
        "alpha_c_max": alpha_c_max,
        "alpha_m_min": alpha_m_min,
        "alpha_m_max": alpha_m_max,
    }

    # Reflect data across boundaries/corners (matching Julia reflect_data)
    p_cognitive, p_manual, weights = reflect_prices(p_cognitive, p_manual, weights)

    if verbose:
        print(f"  Final sample size: {len(p_cognitive):,}")
        print(f"  p_cognitive range: [{p_cognitive.min():.6f}, {p_cognitive.max():.6f}]")
        print(f"  p_manual range: [{p_manual.min():.6f}, {p_manual.max():.6f}]")
        print(f"  alpha_c range: [{alpha_c_min:.6f}, {alpha_c_max:.6f}]")
        print(f"  alpha_m range: [{alpha_m_min:.6f}, {alpha_m_max:.6f}]")

    return p_cognitive, p_manual, weights, bounds


def compute_price_kde(
    p_cognitive: np.ndarray,
    p_manual: np.ndarray,
    weights: np.ndarray,
    config: PriceKDEConfig,
    grid_bounds: Optional[Dict[str, float]] = None
) -> PriceKDEResult:
    """
    Compute 2D weighted KDE for price distribution.

    Parameters
    ----------
    p_cognitive : np.ndarray
        Cognitive prices
    p_manual : np.ndarray
        Manual prices
    weights : np.ndarray
        Sample weights
    config : PriceKDEConfig
        Configuration

    Returns
    -------
    result : PriceKDEResult
        KDE results with 2D density
    """
    start_time = time.time()

    if config.verbose:
        print(f"\n{'='*80}")
        print("COMPUTING 2D PRICE KDE")
        print(f"{'='*80}")
        print(f"  Mode: {'RESAMPLING' if config.use_resampling else 'FULL DATASET'}")
        print(f"  Samples: {len(p_cognitive):,}")
        bw_str = f"{config.bandwidth[0]:.4f}" if config.isotropic else f"({config.bandwidth[0]:.4f}, {config.bandwidth[1]:.4f})"
        print(f"  Bandwidth: {bw_str}")
        print(f"  Grid size: {config.grid_size}×{config.grid_size}")
        print(f"{'='*80}\n")

    # Store data statistics (using reflected data)
    data_stats = {
        'n_samples': len(p_cognitive),
        'pc_min': float(p_cognitive.min()),
        'pc_max': float(p_cognitive.max()),
        'pm_min': float(p_manual.min()),
        'pm_max': float(p_manual.max()),
        'pc_mean': float(np.average(p_cognitive, weights=weights)),
        'pm_mean': float(np.average(p_manual, weights=weights))
    }

    # Normalize weights
    weights_normalized = weights / np.sum(weights)

    # Prepare data for KDE
    if config.use_resampling and len(p_cognitive) > config.max_samples:
        if config.verbose:
            print(f"  Resampling to {config.max_samples:,} samples...", end=' ', flush=True)
        resample_start = time.time()

        rng = np.random.RandomState(config.random_seed)
        indices = rng.choice(len(p_cognitive), size=config.max_samples, replace=True, p=weights_normalized)

        data_for_kde = np.vstack([p_cognitive[indices], p_manual[indices]]).T
        weights_for_kde = None  # Resampled data doesn't need weights

        if config.verbose:
            print(f"done in {time.time() - resample_start:.2f}s")
    else:
        data_for_kde = np.vstack([p_cognitive, p_manual]).T
        weights_for_kde = weights_normalized

    # Calculate Scott's rule bandwidth for reference
    n_effective = len(data_for_kde)
    scott_bw_c = n_effective ** (-1.0 / 6.0) * np.std(data_for_kde[:, 0])
    scott_bw_m = n_effective ** (-1.0 / 6.0) * np.std(data_for_kde[:, 1])

    if config.verbose:
        print(f"  Scott's bandwidth: ({scott_bw_c:.4f}, {scott_bw_m:.4f})")
        print(f"  Custom bandwidth: ({config.bandwidth[0]:.4f}, {config.bandwidth[1]:.4f})")

    # Create explicit grid based on original (pre-reflection) range
    # Target grid (original bounds) and extended grid (for FFTKDE support)
    eps = 1e-6
    if grid_bounds is not None:
        pc_target_min = grid_bounds["pc_min"]
        pc_target_max = grid_bounds["pc_max"]
        pm_target_min = grid_bounds["pm_min"]
        pm_target_max = grid_bounds["pm_max"]
    else:
        pc_target_min = float(p_cognitive.min())
        pc_target_max = float(p_cognitive.max())
        pm_target_min = float(p_manual.min())
        pm_target_max = float(p_manual.max())

    # Extend bounds to include reflected data plus small padding
    pc_ext_min = min(pc_target_min, float(p_cognitive.min())) - eps
    pc_ext_max = max(pc_target_max, float(p_cognitive.max())) + eps
    pm_ext_min = min(pm_target_min, float(p_manual.min())) - eps
    pm_ext_max = max(pm_target_max, float(p_manual.max())) + eps

    grid_size = config.grid_size
    grid_size_ext = grid_size * 3  # denser grid for KDE evaluation

    pc_vals_target = np.linspace(pc_target_min, pc_target_max, grid_size)
    pm_vals_target = np.linspace(pm_target_min, pm_target_max, grid_size)

    pc_vals_ext = np.linspace(pc_ext_min, pc_ext_max, grid_size_ext)
    pm_vals_ext = np.linspace(pm_ext_min, pm_ext_max, grid_size_ext)

    # Create 2D KDE using FFTKDE
    if config.verbose:
        print(f"  Creating and evaluating 2D FFTKDE on {config.grid_size}×{config.grid_size} grid...", end=' ', flush=True)
    kde_start = time.time()

    # For 2D FFTKDE with anisotropic bandwidth, we need to specify bandwidth per dimension
    # FFTKDE expects bw to be a scalar or array-like with same dimension as data
    if config.isotropic:
        kde = FFTKDE(bw=config.bandwidth[0], kernel='gaussian')
    else:
        # Anisotropic bandwidth: different for each dimension
        kde = FFTKDE(bw=config.bandwidth, kernel='gaussian')

    # Fit KDE
    kde.fit(data_for_kde, weights=weights_for_kde)

    # Create meshgrid for evaluation on extended grid
    pc_grid_eval, pm_grid_eval = np.meshgrid(pc_vals_ext, pm_vals_ext, indexing='ij')
    eval_points = np.vstack([pc_grid_eval.ravel(), pm_grid_eval.ravel()]).T

    # Evaluate on explicit grid
    density = kde.evaluate(eval_points)

    # Reshape density to extended 2D grid
    density_ext = density.reshape(grid_size_ext, grid_size_ext)

    # Bilinear interpolation from extended grid to target grid
    # First interpolate along pm axis
    interp_pm = np.empty((grid_size_ext, grid_size))
    for i in range(grid_size_ext):
        interp_pm[i, :] = np.interp(pm_vals_target, pm_vals_ext, density_ext[i, :])
    density_target = np.empty((grid_size, grid_size))
    for j in range(grid_size):
        density_target[:, j] = np.interp(pc_vals_target, pc_vals_ext, interp_pm[:, j])

    # Normalize
    density = density_target / np.sum(density_target)

    if config.verbose:
        print(f"done in {time.time() - kde_start:.2f}s")

    # Create meshgrid for statistics
    pc_grid, pm_grid = np.meshgrid(pc_vals_target, pm_vals_target)

    # Calculate statistics
    stats = {
        'sum': float(np.sum(density)),
        'max': float(np.max(density)),
        'min': float(np.min(density)),
        'mean_pc': float(np.sum(pc_grid * density)),
        'mean_pm': float(np.sum(pm_grid * density))
    }

    computation_time = time.time() - start_time

    if config.verbose:
        print(f"\n  Total computation time: {computation_time:.2f}s")
        print(f"  Density sum: {stats['sum']:.10f}")
        print(f"  Density max: {stats['max']:.6e}")
        print(f"{'='*80}\n")

    return PriceKDEResult(
        p_cognitive=pc_vals_target,
        p_manual=pm_vals_target,
        price_density=density,
        config=config,
        stats=stats,
        computation_time=computation_time,
        data_stats=data_stats
    )


def run_price_kde_experiment(
    data_file: Union[str, Path],
    config: PriceKDEConfig,
    cache_dir: Optional[Union[str, Path]] = None,
    force_recompute: bool = False
) -> PriceKDEResult:
    """
    Run complete 2D price KDE experiment with optional caching.

    Parameters
    ----------
    data_file : str or Path
        Path to input .dta file
    config : PriceKDEConfig
        KDE configuration
    cache_dir : str or Path, optional
        Directory for caching
    force_recompute : bool
        Ignore cache

    Returns
    -------
    result : PriceKDEResult
        KDE results
    """
    # Check cache
    if cache_dir is not None and not force_recompute:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"price_kde_{config.get_cache_key()}.npz"

        if cache_file.exists():
            if config.verbose:
                print(f"\n✓ Loading cached result from {cache_file}")
            return PriceKDEResult.load(cache_file)

    # Load data
    p_cognitive, p_manual, weights, bounds = load_price_data(
        data_file,
        rho=config.rho,
        lower_quantile=config.lower_quantile,
        upper_quantile=config.upper_quantile,
        verbose=config.verbose
    )

    # Compute KDE
    result = compute_price_kde(p_cognitive, p_manual, weights, config, grid_bounds=bounds)

    # Save to cache
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"price_kde_{config.get_cache_key()}.npz"
        result.save(cache_file)
        if config.verbose:
            print(f"✓ Saved result to {cache_file}")

    return result
