"""
z_firm_v Kernel Density Estimation Module

This module provides a clean, well-documented API for performing weighted KDE
on z_firm_v (firm productivity) data from taxation models.

Uses KDEpy.FFTKDE for fast FFT-based kernel density estimation.

Features:
- Full dataset KDE (uses all weighted samples with FFTKDE)
- Resampling mode (weighted resampling for speed)
- Flexible bandwidth control
- Quantile-based data clamping
- Comprehensive statistics calculation
- Result caching and loading
- FFT-based O(n log n) computation (much faster than scipy for large datasets)

Author: Claude Code
Date: 2025-10-26
Updated: 2025-10-26 (switched from scipy to KDEpy.FFTKDE)
"""

import time
from pathlib import Path
from typing import Tuple, Dict, Optional, Union
import hashlib

import numpy as np
import pandas as pd
from KDEpy import FFTKDE


class ZKDEConfig:
    """Configuration for z_firm_v KDE computation.

    Attributes
    ----------
    bandwidth : float
        Absolute bandwidth value for KDE (not a Scott's rule multiplier)
    grid_size : int
        Number of grid points for density evaluation
    lower_quantile : float
        Lower quantile for data clamping (e.g., 0.01 = 1%)
    upper_quantile : float
        Upper quantile for data clamping (e.g., 0.99 = 99%)
    use_resampling : bool
        If True, use weighted resampling; if False, use full dataset
    max_samples : int
        Maximum samples when resampling (ignored if use_resampling=False)
    random_seed : int
        Random seed for reproducible resampling
    verbose : bool
        Print progress messages
    """

    def __init__(
        self,
        bandwidth: float = 0.01,
        grid_size: int = 10000,
        lower_quantile: float = 0.01,
        upper_quantile: float = 0.99,
        use_resampling: bool = False,
        max_samples: int = 100000,
        random_seed: int = 42,
        verbose: bool = True
    ):
        self.bandwidth = bandwidth
        self.grid_size = grid_size
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.use_resampling = use_resampling
        self.max_samples = max_samples
        self.random_seed = random_seed
        self.verbose = verbose

    def __repr__(self):
        return (f"ZKDEConfig(bandwidth={self.bandwidth:.6f}, "
                f"quantiles=[{self.lower_quantile:.2f}, {self.upper_quantile:.2f}], "
                f"resampling={self.use_resampling})")

    def to_dict(self):
        """Convert config to dictionary."""
        return {
            'bandwidth': self.bandwidth,
            'grid_size': self.grid_size,
            'lower_quantile': self.lower_quantile,
            'upper_quantile': self.upper_quantile,
            'use_resampling': self.use_resampling,
            'max_samples': self.max_samples,
            'random_seed': self.random_seed
        }

    def get_cache_key(self) -> str:
        """Generate unique cache key for this configuration."""
        config_str = (f"{self.bandwidth:.10f}_{self.grid_size}_"
                     f"{self.lower_quantile:.4f}_{self.upper_quantile:.4f}_"
                     f"{self.use_resampling}_{self.max_samples}_{self.random_seed}")
        return hashlib.md5(config_str.encode()).hexdigest()[:16]


class ZKDEResult:
    """Container for KDE results.

    Attributes
    ----------
    z_vals : np.ndarray
        Grid points where density was evaluated
    z_dist : np.ndarray
        Probability density values (normalized to sum to 1)
    config : ZKDEConfig
        Configuration used to generate this result
    stats : dict
        Statistics about the distribution (mean, std, quantiles, etc.)
    computation_time : float
        Time taken to compute KDE (seconds)
    data_stats : dict
        Statistics about the raw data before KDE
    """

    def __init__(
        self,
        z_vals: np.ndarray,
        z_dist: np.ndarray,
        config: ZKDEConfig,
        stats: dict,
        computation_time: float,
        data_stats: dict
    ):
        self.z_vals = z_vals
        self.z_dist = z_dist
        self.config = config
        self.stats = stats
        self.computation_time = computation_time
        self.data_stats = data_stats

    def save(self, filepath: Union[str, Path]):
        """Save result to .npz file."""
        filepath = Path(filepath)
        np.savez(
            filepath,
            z_vals=self.z_vals,
            z_dist=self.z_dist,
            config=self.config.to_dict(),
            stats=self.stats,
            computation_time=self.computation_time,
            data_stats=self.data_stats
        )

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> 'ZKDEResult':
        """Load result from .npz file."""
        data = np.load(filepath, allow_pickle=True)

        # Reconstruct config
        config_dict = data['config'].item()
        config = ZKDEConfig(**config_dict)

        return cls(
            z_vals=data['z_vals'],
            z_dist=data['z_dist'],
            config=config,
            stats=data['stats'].item(),
            computation_time=float(data['computation_time']),
            data_stats=data['data_stats'].item()
        )

    def __repr__(self):
        return (f"ZKDEResult(bandwidth={self.config.bandwidth:.6f}, "
                f"mean={self.stats['mean']:.4f}, "
                f"time={self.computation_time:.2f}s)")


def load_z_data(
    data_file: Union[str, Path],
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
    z_column: str = 'z_firm',
    verbose: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load and prepare z_firm data from Stata file.

    Parameters
    ----------
    data_file : str or Path
        Path to .dta file containing z_firm (or z_firm_v) and perwt columns
    lower_quantile : float
        Lower quantile for clamping (default: 0.01 = 1%)
    upper_quantile : float
        Upper quantile for clamping (default: 0.99 = 99%)
    z_column : str
        Name of z column (default: 'z_firm')
    verbose : bool
        Print progress information

    Returns
    -------
    z_values : np.ndarray
        z_firm values (clamped to quantile range)
    weights : np.ndarray
        Sample weights (perwt)

    Examples
    --------
    >>> z_values, weights = load_z_data('data/acs_individual_5pct_tau030_eta11.dta')
    >>> print(f"Loaded {len(z_values):,} samples")
    """
    if verbose:
        print(f"\nLoading data from {data_file}...")

    start_time = time.time()

    # Load Stata file
    df = pd.read_stata(data_file)

    # Remove missing values
    required_cols = [z_column, 'perwt']
    df = df.dropna(subset=required_cols)

    z_values = df[z_column].values
    weights = df['perwt'].values

    if verbose:
        print(f"  Loaded {len(z_values):,} samples in {time.time() - start_time:.2f}s")

    # Apply quantile clamping
    if verbose:
        print(f"  Applying quantile clamping [{lower_quantile:.0%}, {upper_quantile:.0%}]...")

    weights_norm = weights / weights.sum()
    sorted_idx = np.argsort(z_values)
    cumsum_weights = np.cumsum(weights_norm[sorted_idx])

    lower_idx = np.searchsorted(cumsum_weights, lower_quantile)
    upper_idx = np.searchsorted(cumsum_weights, upper_quantile)

    z_min = z_values[sorted_idx[lower_idx]]
    z_max = z_values[sorted_idx[upper_idx]]

    mask = (z_values >= z_min) & (z_values <= z_max)
    z_values = z_values[mask]
    weights = weights[mask]

    if verbose:
        print(f"  Final sample size: {len(z_values):,}")
        print(f"  z range: [{z_values.min():.6f}, {z_values.max():.6f}]")
        print(f"  Weighted mean: {np.average(z_values, weights=weights):.6f}")
        print(f"  Weighted std: {np.sqrt(np.average((z_values - np.average(z_values, weights=weights))**2, weights=weights)):.6f}")

    return z_values, weights


def compute_kde(
    z_values: np.ndarray,
    weights: np.ndarray,
    config: ZKDEConfig
) -> ZKDEResult:
    """
    Compute weighted KDE for z_firm_v data.

    Parameters
    ----------
    z_values : np.ndarray
        z_firm_v values
    weights : np.ndarray
        Sample weights
    config : ZKDEConfig
        Configuration for KDE computation

    Returns
    -------
    result : ZKDEResult
        KDE results with density, statistics, and metadata

    Examples
    --------
    >>> config = ZKDEConfig(bandwidth=0.01, use_resampling=True)
    >>> result = compute_kde(z_values, weights, config)
    >>> print(f"Mean: {result.stats['mean']:.4f}")
    """
    start_time = time.time()

    if config.verbose:
        print(f"\n{'='*80}")
        print("COMPUTING WEIGHTED KDE")
        print(f"{'='*80}")
        print(f"  Mode: {'RESAMPLING' if config.use_resampling else 'FULL DATASET'}")
        print(f"  Samples: {len(z_values):,}")
        print(f"  Bandwidth: {config.bandwidth:.6f}")
        print(f"  Grid size: {config.grid_size:,}")
        print(f"{'='*80}\n")

    # Store original data statistics
    data_stats = {
        'n_samples': len(z_values),
        'z_min': float(z_values.min()),
        'z_max': float(z_values.max()),
        'z_mean': float(np.average(z_values, weights=weights)),
        'z_std': float(np.sqrt(np.average((z_values - np.average(z_values, weights=weights))**2, weights=weights)))
    }

    # Normalize weights
    weights_normalized = weights / np.sum(weights)

    # Resampling if requested
    if config.use_resampling and len(z_values) > config.max_samples:
        if config.verbose:
            print(f"  Resampling to {config.max_samples:,} samples...", end=' ', flush=True)
        resample_start = time.time()

        rng = np.random.RandomState(config.random_seed)
        indices = rng.choice(len(z_values), size=config.max_samples, replace=True, p=weights_normalized)
        z_resampled = z_values[indices]
        weights_resampled = None  # Unweighted after resampling

        if config.verbose:
            print(f"done in {time.time() - resample_start:.2f}s")

        data_for_kde = z_resampled
        weights_for_kde = weights_resampled
    else:
        # Use full dataset with weights
        data_for_kde = z_values
        weights_for_kde = weights_normalized

    # Compute Scott's bandwidth for reference
    std_val = np.std(z_values)
    n = len(data_for_kde)
    scott_bw = n**(-1.0/5.0) * std_val

    if config.verbose:
        print(f"  Scott's bandwidth: {scott_bw:.6f}")
        print(f"  Custom bandwidth: {config.bandwidth:.6f} ({config.bandwidth/scott_bw:.2f}× Scott's)")
        print(f"  Creating and evaluating FFTKDE on {config.grid_size:,} grid points...", end=' ', flush=True)

    kde_start = time.time()

    # Create explicit grid based on filtered data range for KDE
    # BUT extend it slightly to ensure all data points are inside
    z_min_data = data_for_kde.min()
    z_max_data = data_for_kde.max()

    # Extend grid slightly beyond data range (required by FFTKDE)
    grid_padding = (z_max_data - z_min_data) * 0.01  # 1% padding
    z_vals = np.linspace(z_min_data - grid_padding, z_max_data + grid_padding, config.grid_size)

    # Create FFTKDE and evaluate on explicit grid
    kde = FFTKDE(bw=config.bandwidth, kernel='gaussian')
    z_dist = kde.fit(data_for_kde, weights=weights_for_kde).evaluate(z_vals)

    # Normalize to sum to 1 (FFTKDE should already do this, but ensure it)
    z_dist = z_dist / np.trapz(z_dist, z_vals)

    if config.verbose:
        print(f"done in {time.time() - kde_start:.2f}s")

    # Calculate statistics
    stats = calculate_statistics(z_vals, z_dist, verbose=False)

    computation_time = time.time() - start_time

    if config.verbose:
        print(f"\n  Total computation time: {computation_time:.2f}s")
        print(f"  Mean: {stats['mean']:.6f}")
        print(f"  Std: {stats['std']:.6f}")
        print(f"  Mode: {stats['mode']:.6f}")
        print(f"{'='*80}\n")

    return ZKDEResult(
        z_vals=z_vals,
        z_dist=z_dist,
        config=config,
        stats=stats,
        computation_time=computation_time,
        data_stats=data_stats
    )


def calculate_statistics(z_vals: np.ndarray, z_dist: np.ndarray, verbose: bool = False) -> dict:
    """
    Calculate comprehensive statistics for a z distribution.

    Parameters
    ----------
    z_vals : np.ndarray
        Grid points
    z_dist : np.ndarray
        Probability density values
    verbose : bool
        Print statistics

    Returns
    -------
    stats : dict
        Dictionary containing:
        - mean, std, mode, peak_density
        - quantiles: q01, q05, q10, q25, q50, q75, q90, q95, q99
    """
    z_dist_norm = z_dist / np.sum(z_dist)

    # Basic statistics
    mean = np.sum(z_vals * z_dist_norm)
    std = np.sqrt(np.sum((z_vals - mean)**2 * z_dist_norm))
    mode_idx = np.argmax(z_dist_norm)
    mode = z_vals[mode_idx]
    peak_density = z_dist_norm[mode_idx]

    # Quantiles
    cdf = np.cumsum(z_dist_norm)
    quantiles = {
        'q01': z_vals[np.searchsorted(cdf, 0.01)],
        'q05': z_vals[np.searchsorted(cdf, 0.05)],
        'q10': z_vals[np.searchsorted(cdf, 0.10)],
        'q25': z_vals[np.searchsorted(cdf, 0.25)],
        'q50': z_vals[np.searchsorted(cdf, 0.50)],
        'q75': z_vals[np.searchsorted(cdf, 0.75)],
        'q90': z_vals[np.searchsorted(cdf, 0.90)],
        'q95': z_vals[np.searchsorted(cdf, 0.95)],
        'q99': z_vals[np.searchsorted(cdf, 0.99)]
    }

    stats = {
        'mean': float(mean),
        'std': float(std),
        'mode': float(mode),
        'peak_density': float(peak_density),
        **{k: float(v) for k, v in quantiles.items()}
    }

    if verbose:
        print(f"\nDistribution Statistics:")
        print(f"  Mean: {mean:.6f}")
        print(f"  Std:  {std:.6f}")
        print(f"  Mode: {mode:.6f}")
        print(f"  Quantiles:")
        for q, v in quantiles.items():
            print(f"    {q}: {v:.6f}")

    return stats


def run_kde_experiment(
    data_file: Union[str, Path],
    config: ZKDEConfig,
    cache_dir: Optional[Union[str, Path]] = None,
    force_recompute: bool = False
) -> ZKDEResult:
    """
    Run complete KDE experiment with optional caching.

    Parameters
    ----------
    data_file : str or Path
        Path to input .dta file
    config : ZKDEConfig
        KDE configuration
    cache_dir : str or Path, optional
        Directory for caching results (None = no caching)
    force_recompute : bool
        If True, ignore cache and recompute

    Returns
    -------
    result : ZKDEResult
        KDE results

    Examples
    --------
    >>> config = ZKDEConfig(bandwidth=0.01, use_resampling=True)
    >>> result = run_kde_experiment('data/acs_individual_5pct_tau0.dta', config)
    """
    # Check cache
    if cache_dir is not None and not force_recompute:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"z_kde_{config.get_cache_key()}.npz"

        if cache_file.exists():
            if config.verbose:
                print(f"\n✓ Loading cached result from {cache_file}")
            return ZKDEResult.load(cache_file)

    # Load data
    z_values, weights = load_z_data(
        data_file,
        lower_quantile=config.lower_quantile,
        upper_quantile=config.upper_quantile,
        verbose=config.verbose
    )

    # Compute KDE
    result = compute_kde(z_values, weights, config)

    # Save to cache
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"z_kde_{config.get_cache_key()}.npz"
        result.save(cache_file)
        if config.verbose:
            print(f"✓ Saved result to {cache_file}")

    return result
