#!/usr/bin/env python3
"""
Create a single-panel alpha-space density plot normalized by uniform density.

Examples:
  python frontend/plot/plot_alpha_price_log10.py data/price_grid_with_z_N200.npz

  python frontend/plot/plot_alpha_price_log10.py data/price_grid_with_z_N200.npz \
    --output-prefix figures/paper/figure_alpha_price_n200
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


def _default_output_prefix(npz_path: Path) -> Path:
    out_dir = Path("figures/paper")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{npz_path.stem}_alpha_price_log10"


def _resolve_output_prefix(raw: str | None, npz_path: Path) -> Path:
    if raw is None:
        return _default_output_prefix(npz_path)
    prefix = Path(raw)
    if prefix.suffix in {".png", ".pdf"}:
        prefix = prefix.with_suffix("")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    return prefix


def _load_npz(path: Path) -> dict:
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def _centers_to_edges(x: np.ndarray) -> np.ndarray:
    if x.ndim != 1 or x.size < 2:
        raise ValueError("Need at least two grid points to build cell edges.")
    edges = np.empty(x.size + 1, dtype=float)
    edges[1:-1] = 0.5 * (x[:-1] + x[1:])
    edges[0] = x[0] - 0.5 * (x[1] - x[0])
    edges[-1] = x[-1] + 0.5 * (x[-1] - x[-2])
    return edges


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot alpha-space price density using log10 color scale.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python frontend/plot/plot_alpha_price_log10.py data/price_grid_with_z_N200.npz
  python frontend/plot/plot_alpha_price_log10.py data/price_grid_with_z_N200.npz --no-pdf
  python frontend/plot/plot_alpha_price_log10.py data/price_grid_with_z_N200.npz \
    --output-prefix figures/paper/figure_alpha_price_n200
""",
    )
    parser.add_argument("npz_file", type=str, help="Path to NPZ with Pi/pc/pm/rho.")
    parser.add_argument(
        "--output-prefix",
        type=str,
        default=None,
        help="Output prefix (without extension). Defaults to figures/paper/<stem>_alpha_price_log10",
    )
    parser.add_argument(
        "--cmap",
        type=str,
        default="plasma",
        help="Matplotlib colormap (default: plasma)",
    )
    parser.add_argument("--dpi", type=int, default=300, help="PNG DPI (default: 300)")
    parser.add_argument("--no-pdf", action="store_true", help="Do not write PDF output")
    parser.add_argument("--no-show", action="store_true", help="Save only, do not display")
    args = parser.parse_args()

    apply_plot_style()

    npz_path = Path(args.npz_file)
    if not npz_path.exists():
        print(f"Error: NPZ not found: {npz_path}")
        return 1

    data = _load_npz(npz_path)
    required = ["Pi", "pc", "pm"]
    missing = [key for key in required if key not in data]
    if missing:
        print(f"Error: Missing required keys in NPZ: {missing}")
        return 1

    pi = np.asarray(data["Pi"], dtype=float)
    pc = np.asarray(data["pc"], dtype=float)
    pm = np.asarray(data["pm"], dtype=float)
    rho = float(data["rho"]) if "rho" in data else 2.8

    kappa = 1.0 / (2.0 * rho)
    alpha_c = (kappa / pc) ** (1.0 / rho)
    alpha_m = (kappa / pm) ** (1.0 / rho)

    order_c = np.argsort(alpha_c)
    order_m = np.argsort(alpha_m)
    alpha_c = alpha_c[order_c]
    alpha_m = alpha_m[order_m]
    pi = pi[order_c, :][:, order_m]

    # Build alpha-space density and normalize it by the uniform alpha density.
    alpha_c_edges = _centers_to_edges(alpha_c)
    alpha_m_edges = _centers_to_edges(alpha_m)
    delta_c = np.diff(alpha_c_edges)
    delta_m = np.diff(alpha_m_edges)
    cell_area = np.outer(delta_c, delta_m)
    total_area = float(cell_area.sum())
    if total_area <= 0.0:
        print("Error: invalid alpha-space area.")
        return 1
    uniform_density = 1.0 / total_area
    alpha_density = pi / cell_area
    relative_to_uniform = alpha_density / uniform_density

    # Requested color scale: log10 of normalized alpha-space density.
    log10_relative = np.log10(np.clip(relative_to_uniform.T, np.finfo(float).tiny, None))

    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    im = ax.pcolormesh(alpha_c, alpha_m, log10_relative, cmap=args.cmap, shading="auto")

    ax.set_xlabel(r"$\alpha_c$ (Cognitive)")
    ax.set_ylabel(r"$\alpha_m$ (Manual)")
    ax.set_title(r"Skill Density Relative to Uniform ($\log_{10}$)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(alpha_c.min(), alpha_c.max())
    ax.set_ylim(alpha_m.min(), alpha_m.max())
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"$\log_{10}\!\left(f_\alpha / f_\alpha^{\mathrm{unif}}\right)$")
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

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
