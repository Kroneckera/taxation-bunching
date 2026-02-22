#!/usr/bin/env python3
"""
Plot 1D productivity (z) distribution from NPZ files.

Usage:
    python frontend/plot/plot_z_distribution.py data/price_grid_with_z_N100.npz
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FormatStrFormatter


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


def load_npz(filepath: str) -> dict:
    data = np.load(filepath, allow_pickle=True)
    result = {key: data[key] for key in data.files}
    for key in result:
        if isinstance(result[key], np.ndarray) and result[key].ndim == 0:
            result[key] = result[key].item()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot productivity (z) distribution from NPZ files."
    )
    parser.add_argument("npz_file", type=str, help="Path to NPZ file with z_vals/z_dist")
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output directory (default: same as input)",
    )
    parser.add_argument("--dpi", type=int, default=300, help="DPI for saved figures")
    parser.add_argument("--no-show", action="store_true", help="Save only, do not display")
    args = parser.parse_args()

    apply_plot_style()

    npz_path = Path(args.npz_file)
    if not npz_path.exists():
        print(f"Error: File not found: {npz_path}")
        return 1

    data = load_npz(str(npz_path))
    if "z_vals" not in data or "z_dist" not in data:
        print(f"Error: No z distribution found in {npz_path}")
        return 1

    z_vals = data["z_vals"]
    z_dist = data["z_dist"]

    if args.output:
        output_dir = Path(args.output)
    else:
        output_dir = npz_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(1, 1, figsize=(6.5, 4.5))
    ax.fill_between(z_vals, z_dist, alpha=0.25, color="tab:blue")
    ax.plot(z_vals, z_dist, color="tab:blue")
    ax.set_xlabel(r"$z$")
    ax.set_ylabel(r"$f_Z(z)$")
    ax.set_title(r"Productivity Density $f_Z$")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(z_vals.min(), z_vals.max())
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))

    plt.tight_layout(pad=0.1)

    out_path = output_dir / f"{npz_path.stem}_z_density.png"
    plt.savefig(out_path, dpi=args.dpi, bbox_inches="tight", pad_inches=0.0)
    print(f"Saved: {out_path}")

    if not args.no_show:
        plt.show()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
