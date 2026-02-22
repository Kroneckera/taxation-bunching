#!/usr/bin/env python3
"""
Create a single-panel firm productivity (z) histogram in percent units.

Examples:
  python frontend/plot/plot_z_percent_hist.py data/price_grid_with_z_N200.npz

  python frontend/plot/plot_z_percent_hist.py data/price_grid_with_z_N200.npz \
    --bins 30 --output-prefix figures/paper/figure_z_dist_n200
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [serif_font],
            "mathtext.fontset": "cm",
            "axes.titlesize": 20,
            "axes.labelsize": 18,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "lines.linewidth": 1.5,
        }
    )


def _load_npz(path: Path) -> dict:
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def _cdf_from_density(x: np.ndarray, f: np.ndarray) -> np.ndarray:
    area = np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(x))
    cdf = np.concatenate(([0.0], area))
    total = cdf[-1]
    if total <= 0.0:
        raise ValueError("Non-positive total mass in z distribution.")
    return cdf / total


def _default_output_prefix(npz_path: Path) -> Path:
    out_dir = Path("figures/paper")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{npz_path.stem}_z_percent_hist"


def _resolve_output_prefix(raw: str | None, npz_path: Path) -> Path:
    if raw is None:
        return _default_output_prefix(npz_path)
    prefix = Path(raw)
    if prefix.suffix in {".png", ".pdf"}:
        prefix = prefix.with_suffix("")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    return prefix


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot firm productivity z distribution as a percent histogram.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python frontend/plot/plot_z_percent_hist.py data/price_grid_with_z_N200.npz
  python frontend/plot/plot_z_percent_hist.py data/price_grid_with_z_N200.npz --bins 28
  python frontend/plot/plot_z_percent_hist.py data/price_grid_with_z_N200.npz \
    --output-prefix figures/paper/figure_z_dist_n200
""",
    )
    parser.add_argument("npz_file", type=str, help="Path to NPZ with z_vals/z_dist.")
    parser.add_argument("--bins", type=int, default=32, help="Number of bins (default: 32)")
    parser.add_argument(
        "--output-prefix",
        type=str,
        default=None,
        help="Output prefix (without extension). Defaults to figures/paper/<stem>_z_percent_hist",
    )
    parser.add_argument(
        "--color",
        type=str,
        default="#2A9D8F",
        help="Bar color (default: #2A9D8F)",
    )
    parser.add_argument("--dpi", type=int, default=300, help="PNG DPI (default: 300)")
    parser.add_argument("--no-pdf", action="store_true", help="Do not write PDF output")
    parser.add_argument("--no-show", action="store_true", help="Save only, do not display")
    args = parser.parse_args()

    if args.bins < 5:
        print("Error: --bins must be at least 5.")
        return 1

    apply_plot_style()

    npz_path = Path(args.npz_file)
    if not npz_path.exists():
        print(f"Error: NPZ not found: {npz_path}")
        return 1

    data = _load_npz(npz_path)
    if "z_vals" not in data or "z_dist" not in data:
        print("Error: NPZ does not contain z_vals/z_dist.")
        return 1

    z_vals = np.asarray(data["z_vals"], dtype=float)
    z_dist = np.asarray(data["z_dist"], dtype=float)

    order = np.argsort(z_vals)
    z_vals = z_vals[order]
    z_dist = z_dist[order]
    cdf = _cdf_from_density(z_vals, z_dist)

    edges = np.linspace(z_vals.min(), z_vals.max(), args.bins + 1)
    cdf_edges = np.interp(edges, z_vals, cdf)
    masses = np.diff(cdf_edges)
    percents = 100.0 * masses

    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    ax.bar(
        centers,
        percents,
        width=0.95 * widths,
        color=args.color,
        edgecolor="white",
        linewidth=0.4,
        align="center",
    )

    ax.set_xlabel(r"Firms ($z$)")
    ax.set_ylabel("Percent")
    ax.set_title("Firm Productivity Distribution")
    ax.set_xlim(edges.min(), edges.max())
    ax.grid(axis="y", alpha=0.25)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

    fig.tight_layout(pad=0.1)

    prefix = _resolve_output_prefix(args.output_prefix, npz_path)
    png_path = prefix.with_suffix(".png")
    fig.savefig(png_path, dpi=args.dpi, bbox_inches="tight", pad_inches=0.0)
    print(f"Saved: {png_path}")

    if not args.no_pdf:
        pdf_path = prefix.with_suffix(".pdf")
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.0)
        print(f"Saved: {pdf_path}")

    if not args.no_show:
        plt.show()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
