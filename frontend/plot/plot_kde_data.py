#!/usr/bin/env python3
"""
Plot 2D price density from NPZ files in both price and ability coordinates.

Generates a two-panel figure:
1. Price density in (p_c, p_m)
2. Price density in (alpha_c, alpha_m)

Usage:
    python frontend/plot/plot_kde_data.py data/price_grid_with_z_N100.npz
    python frontend/plot/plot_kde_data.py data/price_grid_with_z_N100.npz --output tutorials/runs/...
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LogNorm
from matplotlib.ticker import FormatStrFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable


def _select_serif_font() -> str:
    candidates = [
        "Computer Modern",
        "CMU Serif",
        "Latin Modern Roman",
        "STIX Two Text",
        "Times New Roman",
        "DejaVu Serif",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return "DejaVu Serif"


def apply_plot_style() -> None:
    """Apply project-wide plotting style."""
    serif_font = _select_serif_font()
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [serif_font],
        "mathtext.fontset": "cm",
        "axes.titlesize": 20,
        "axes.labelsize": 18,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "lines.linewidth": 1.5,
    })


def _format_bandwidth(bandwidth) -> str:
    if bandwidth is None:
        return "unknown"
    if isinstance(bandwidth, np.ndarray) and bandwidth.ndim == 0:
        bandwidth = bandwidth.item()
    if isinstance(bandwidth, (list, tuple, np.ndarray)):
        if len(bandwidth) >= 2:
            return f"{bandwidth[0]:.3f},{bandwidth[1]:.3f}"
    try:
        return f"{float(bandwidth):.3f}"
    except (TypeError, ValueError):
        return "unknown"


def load_npz(filepath: str) -> dict:
    """Load NPZ file and return as dictionary."""
    data = np.load(filepath, allow_pickle=True)
    result = {key: data[key] for key in data.files}

    # Convert 0-d arrays to scalars
    for key in result:
        if isinstance(result[key], np.ndarray) and result[key].ndim == 0:
            result[key] = result[key].item()

    return result


def _plot_price_density_pcoords(
    ax: plt.Axes,
    pc: np.ndarray,
    pm: np.ndarray,
    Pi: np.ndarray,
    norm,
    title: str,
) -> None:
    im = ax.pcolormesh(pc, pm, Pi.T, cmap='plasma', shading='auto', norm=norm)
    ax.set_xlabel(r"$p_c$")
    ax.set_ylabel(r"$p_m$")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(pc.min(), pc.max())
    ax.set_ylim(pm.min(), pm.max())
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    return im


def _plot_price_density_alphacoords(
    ax: plt.Axes,
    alpha_c: np.ndarray,
    alpha_m: np.ndarray,
    Pi: np.ndarray,
    norm,
    title: str,
) -> None:
    order_c = np.argsort(alpha_c)
    order_m = np.argsort(alpha_m)
    alpha_c_sorted = alpha_c[order_c]
    alpha_m_sorted = alpha_m[order_m]
    Pi_sorted = Pi[order_c, :][:, order_m]

    im = ax.pcolormesh(
        alpha_c_sorted,
        alpha_m_sorted,
        Pi_sorted.T,
        cmap='plasma',
        shading='auto',
        norm=norm,
    )
    ax.set_xlabel(r"$\alpha_c$")
    ax.set_ylabel(r"$\alpha_m$")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(alpha_c_sorted.min(), alpha_c_sorted.max())
    ax.set_ylim(alpha_m_sorted.min(), alpha_m_sorted.max())
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    return im


def print_summary(data: dict) -> None:
    """Print summary statistics of the data."""
    print("\n" + "="*60)
    print("DATA SUMMARY")
    print("="*60)

    N = data['N']
    rho = data.get('rho', 2.8)
    bandwidth = data.get('bandwidth', 'unknown')

    print(f"Grid size: N = {N} ({N}×{N} = {N*N:,} types)")
    print(f"CES parameter: ρ = {rho}")
    print(f"Bandwidth: {bandwidth}")

    Pi = data['Pi']
    print(f"\nPrice density (Π):")
    print(f"  Sum: {Pi.sum():.10f}")
    print(f"  Min: {Pi.min():.6e}")
    print(f"  Max: {Pi.max():.6e}")

    pc, pm = data['pc'], data['pm']
    print(f"\nPrice ranges:")
    print(f"  p_c: [{pc.min():.4f}, {pc.max():.4f}]")
    print(f"  p_m: [{pm.min():.4f}, {pm.max():.4f}]")

    kappa = 1.0 / (2 * rho)
    alpha_c = (kappa / pc) ** (1 / rho)
    alpha_m = (kappa / pm) ** (1 / rho)
    print(f"\nAbility ranges:")
    print(f"  α_c: [{alpha_c.min():.4f}, {alpha_c.max():.4f}]")
    print(f"  α_m: [{alpha_m.min():.4f}, {alpha_m.max():.4f}]")

    if 'z_vals' in data and 'z_dist' in data:
        print("\nNote: z distribution is plotted separately.")

    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Plot price density in p and alpha coordinates',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python frontend/plot/plot_kde_data.py data/price_grid_with_z_N100.npz
  python frontend/plot/plot_kde_data.py data/price_grid_with_z_N100.npz --output tutorials/runs/.../plots
  python frontend/plot/plot_kde_data.py data/price_grid_with_z_N100.npz --log-scale
"""
    )

    parser.add_argument('npz_file', type=str, help='Path to NPZ file')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='Output directory for plots (default: same as input)')
    parser.add_argument('--log-scale', action='store_true',
                        help='Use log scale for density heatmap')
    parser.add_argument('--no-show', action='store_true',
                        help='Do not display plots (save only)')
    parser.add_argument('--dpi', type=int, default=300,
                        help='DPI for saved figures (default: 300)')

    args = parser.parse_args()

    apply_plot_style()

    # Load data
    npz_path = Path(args.npz_file)
    if not npz_path.exists():
        print(f"Error: File not found: {npz_path}")
        return 1

    print(f"Loading {npz_path}...")
    data = load_npz(str(npz_path))

    # Print summary
    print_summary(data)

    # Determine output directory
    if args.output:
        output_dir = Path(args.output)
    else:
        output_dir = npz_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate base filename
    base_name = npz_path.stem

    # Extract data
    Pi = data["Pi"]
    pc = data["pc"]
    pm = data["pm"]
    rho = data.get("rho", 2.8)
    N = data.get("N", len(pc))
    bw_label = _format_bandwidth(data.get("bandwidth"))
    kappa = 1.0 / (2 * rho)
    alpha_c = (kappa / pc) ** (1 / rho)
    alpha_m = (kappa / pm) ** (1 / rho)

    # Shared color scale
    if args.log_scale:
        vmin = Pi[Pi > 0].min()
        vmax = Pi.max()
        norm = LogNorm(vmin=vmin, vmax=vmax)
    else:
        norm = None

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    title_p = f"Price density in price space\nN={N}, bandwidth={bw_label}"
    title_a = f"Price density in ability space\nN={N}, bandwidth={bw_label}"

    im_p = _plot_price_density_pcoords(axes[0], pc, pm, Pi, norm, title_p)
    im_a = _plot_price_density_alphacoords(axes[1], alpha_c, alpha_m, Pi, norm, title_a)

    # One colorbar aligned to the right panel
    divider = make_axes_locatable(axes[1])
    cax = divider.append_axes("right", size="4%", pad=0.06)
    cbar = fig.colorbar(im_a, cax=cax)
    cbar.ax.set_ylabel(r"$\Pi$", rotation=90)
    cbar.formatter = FormatStrFormatter("%.2e")
    cbar.update_ticks()

    plt.tight_layout(pad=0.1)

    # Save figure
    main_path = output_dir / f"{base_name}_price_density.png"
    plt.savefig(main_path, dpi=args.dpi, bbox_inches='tight', pad_inches=0.0)
    print(f"Saved: {main_path}")

    if not args.no_show:
        plt.show()

    print(f"\nPlots saved to: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
