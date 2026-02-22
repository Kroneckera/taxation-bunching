#!/usr/bin/env python3
"""
Generate Figure-6-style allocation contour plots from a solver solution (.jld2).

This script writes four separate colorful files (one panel per file):
1. Manual tasks:      log10(x_m)
2. Cognitive tasks:   log10(x_c)
3. Consumption:       log10(c)
4. Firm:              log10(z)

The x/y axes are in alpha space:
  x-axis: alpha_c (Cognitive)
  y-axis: alpha_m (Manual)

Usage examples:
  python frontend/plot/plot_figure6_from_solution.py \
    tutorials/runs/psd_n100_empirical_g0_z/solutions/solver/solver_empirical_gamma0_N100.jld2

  python frontend/plot/plot_figure6_from_solution.py \
    tutorials/runs/psd_n100_uniform_g0_oo0/solutions/solver/solver_uniform_gamma0_N100.jld2 \
    --output-dir figures/paper --prefix figure6_uniform_n100 --levels 15
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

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


def _quantile_limits(arr: np.ndarray, qlow: float = 0.01, qhigh: float = 0.99) -> Tuple[float, float]:
    flat = arr[np.isfinite(arr)]
    if flat.size == 0:
        return 0.0, 1.0
    lo = float(np.quantile(flat, qlow))
    hi = float(np.quantile(flat, qhigh))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(np.nanmin(flat))
        hi = float(np.nanmax(flat))
        if hi <= lo:
            hi = lo + 1e-6
    return lo, hi


def _full_limits(arr: np.ndarray) -> Tuple[float, float]:
    flat = arr[np.isfinite(arr)]
    if flat.size == 0:
        return 0.0, 1.0
    lo = float(np.nanmin(flat))
    hi = float(np.nanmax(flat))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        hi = lo + 1e-6
    return lo, hi


def _centers_to_edges(x: np.ndarray) -> np.ndarray:
    if x.ndim != 1 or x.size < 2:
        raise ValueError("Need at least 2 points for edges.")
    edges = np.empty(x.size + 1, dtype=float)
    edges[1:-1] = 0.5 * (x[:-1] + x[1:])
    edges[0] = x[0] - 0.5 * (x[1] - x[0])
    edges[-1] = x[-1] + 0.5 * (x[-1] - x[-2])
    return edges


def _julia_literal(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace('"', '\\"')


def load_solution_arrays(
    solution_path: Path,
    *,
    julia_cmd: str = "julia",
    julia_project: str = ".",
) -> Dict[str, np.ndarray]:
    """
    Load solver arrays via a Julia one-shot that exports an NPZ to stdout path.
    """
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory(prefix="fig6_solution_") as tmpdir:
        tmp_npz = Path(tmpdir) / "solution_arrays.npz"
        julia_code = f"""
using JLD2, NPZ
path = "{_julia_literal(solution_path.resolve())}"
obj = load(path)["single_stored_object"]
f = getfield(obj, 1)
p  = Array{{Float64,3}}(f[1])
z  = Array{{Float64,2}}(f[6])
c  = Array{{Float64,2}}(f[7])
xc = Array{{Float64,2}}(f[8])
xm = Array{{Float64,2}}(f[9])
gamma = Float64(f[18])
NPZ.npzwrite("{_julia_literal(tmp_npz)}", Dict(
    "p" => p, "z" => z, "c" => c, "xc" => xc, "xm" => xm, "gamma" => gamma
))
println("{_julia_literal(tmp_npz)}")
"""
        completed = subprocess.run(
            [julia_cmd, f"--project={julia_project}", "-e", julia_code],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "Failed to load .jld2 solution via Julia.\n"
                f"stdout:\n{completed.stdout}\n"
                f"stderr:\n{completed.stderr}\n"
            )
        data = np.load(tmp_npz, allow_pickle=True)
        return {k: np.asarray(data[k]) for k in data.files}


def build_alpha_axes(
    p: np.ndarray,
    rho: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    kappa = 1.0 / (2.0 * rho)
    pc = np.asarray(p[0, :, 0], dtype=float)
    pm = np.asarray(p[1, 0, :], dtype=float)
    alpha_c = (kappa / pc) ** (1.0 / rho)
    alpha_m = (kappa / pm) ** (1.0 / rho)
    order_c = np.argsort(alpha_c)
    order_m = np.argsort(alpha_m)
    return alpha_c[order_c], alpha_m[order_m], order_c, order_m


def transform_panels(
    arrays: Dict[str, np.ndarray],
    alpha_c: np.ndarray,
    alpha_m: np.ndarray,
    order_c: np.ndarray,
    order_m: np.ndarray,
    rho: float,
) -> Dict[str, np.ndarray]:
    c_raw = np.asarray(arrays["c"], dtype=float)
    xc_raw = np.asarray(arrays["xc"], dtype=float)
    xm_raw = np.asarray(arrays["xm"], dtype=float)
    z = np.asarray(arrays["z"], dtype=float)
    gamma = float(arrays.get("gamma", 0.0))

    # Match frontend/cli/run_2d_experiment.jl (to_levels):
    # c levels = inverse utility transform, and task levels are x^(1/rho).
    if np.isclose(gamma, 0.0, atol=1e-8):
        c_levels = c_raw
    elif np.isclose(gamma, 1.0, atol=1e-8):
        c_levels = np.exp(c_raw)
    else:
        base = 1.0 + (1.0 - gamma) * c_raw
        c_levels = np.where(base > 0.0, np.power(base, 1.0 / (1.0 - gamma)), np.nan)

    xc_levels = np.power(np.clip(xc_raw, 0.0, None), 1.0 / rho)
    xm_levels = np.power(np.clip(xm_raw, 0.0, None), 1.0 / rho)

    def safe_log10(a: np.ndarray, floor: float = 1e-12, name: str = "") -> np.ndarray:
        vals = np.asarray(a, dtype=float)
        nonpositive = int(np.count_nonzero(vals <= 0.0))
        if nonpositive > 0:
            print(f"Warning: {name} has {nonpositive} non-positive values; clipping at {floor}.")
        return np.log10(np.clip(vals, floor, None))

    # Reorder to match increasing alpha axes.
    out = {
        "manual_tasks": safe_log10(xm_levels[order_c, :][:, order_m], name="x_m_level").T,
        "cognitive_tasks": safe_log10(xc_levels[order_c, :][:, order_m], name="x_c_level").T,
        "consumption": safe_log10(c_levels[order_c, :][:, order_m], name="c_level").T,
        "firm": safe_log10(z[order_c, :][:, order_m], name="z").T,
    }
    # Ensure panel arrays match (len(alpha_m), len(alpha_c)).
    expected_shape = (alpha_m.size, alpha_c.size)
    for key, value in out.items():
        if value.shape != expected_shape:
            raise ValueError(f"Panel {key} has shape {value.shape}, expected {expected_shape}.")
    return out


def plot_single_panel(
    alpha_c: np.ndarray,
    alpha_m: np.ndarray,
    panel: np.ndarray,
    title: str,
    cbar_label: str,
    out_prefix: Path,
    cmap: str,
    levels: int,
    use_quantile_clims: bool,
    dpi: int,
    no_pdf: bool,
) -> None:
    lo, hi = _quantile_limits(panel, 0.01, 0.99) if use_quantile_clims else _full_limits(panel)
    level_vals = np.linspace(lo, hi, levels)

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    cf = ax.contourf(alpha_c, alpha_m, panel, levels=level_vals, cmap=cmap, extend="both")
    ax.contour(alpha_c, alpha_m, panel, levels=level_vals, colors="white", linewidths=0.35, alpha=0.25)

    ax.set_xlabel("Cognitive")
    ax.set_ylabel("Manual")
    ax.set_title(title)
    ax.set_xlim(alpha_c.min(), alpha_c.max())
    ax.set_ylim(alpha_m.min(), alpha_m.max())
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.grid(False)

    cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    if cbar_label:
        cbar.set_label(cbar_label)
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

    fig.tight_layout(pad=0.1)

    png_path = out_prefix.with_suffix(".png")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.0)
    print(f"Saved: {png_path}")
    if not no_pdf:
        pdf_path = out_prefix.with_suffix(".pdf")
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.0)
        print(f"Saved: {pdf_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate 4 Figure-6-style log10 contour plots from a solver .jld2 solution.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python frontend/plot/plot_figure6_from_solution.py \
    tutorials/runs/psd_n100_empirical_g0_z/solutions/solver/solver_empirical_gamma0_N100.jld2

  python frontend/plot/plot_figure6_from_solution.py \
    tutorials/runs/psd_n100_uniform_g0_oo0/solutions/solver/solver_uniform_gamma0_N100.jld2 \
    --output-dir figures/paper --prefix figure6_uniform_n100 --levels 14 --cmap plasma
""",
    )
    parser.add_argument("solution_file", type=str, help="Path to solver .jld2 file.")
    parser.add_argument(
        "--rho",
        type=float,
        default=2.8,
        help="CES rho used for alpha transform from prices (default: 2.8).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="figures/paper",
        help="Output directory for the 4 panel files (default: figures/paper).",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default=None,
        help="Filename prefix. Default: <solution_stem>_figure6",
    )
    parser.add_argument(
        "--cmap",
        type=str,
        default="plasma",
        help="Colormap for all panels (default: plasma).",
    )
    parser.add_argument(
        "--levels",
        type=int,
        default=26,
        help="Number of contour levels per panel (default: 26).",
    )
    parser.add_argument(
        "--use-quantile-clims",
        action="store_true",
        help="Use 1%%-99%% quantile limits instead of full panel min/max.",
    )
    parser.add_argument(
        "--julia-cmd",
        type=str,
        default="julia",
        help="Julia executable used to extract .jld2 arrays (default: julia).",
    )
    parser.add_argument(
        "--julia-project",
        type=str,
        default=".",
        help="Julia project path passed as --project=<path> (default: .).",
    )
    parser.add_argument("--dpi", type=int, default=300, help="PNG DPI (default: 300).")
    parser.add_argument("--no-pdf", action="store_true", help="Write PNG only.")
    parser.add_argument("--no-show", action="store_true", help="Accepted for interface parity; plots are saved only.")
    args = parser.parse_args()

    if args.levels < 6:
        print("Error: --levels must be >= 6")
        return 1

    solution_path = Path(args.solution_file)
    if not solution_path.exists():
        print(f"Error: solution file not found: {solution_path}")
        return 1

    apply_plot_style()

    arrays = load_solution_arrays(
        solution_path,
        julia_cmd=args.julia_cmd,
        julia_project=args.julia_project,
    )
    alpha_c, alpha_m, order_c, order_m = build_alpha_axes(arrays["p"], float(args.rho))
    panels = transform_panels(arrays, alpha_c, alpha_m, order_c, order_m, float(args.rho))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix if args.prefix else f"{solution_path.stem}_figure6"

    panel_specs = [
        ("manual_tasks", "Manual Tasks", ""),
        ("cognitive_tasks", "Cognitive Tasks", ""),
        ("consumption", "Consumption", ""),
        ("firm", "Firm", ""),
    ]

    for key, title, cbar_label in panel_specs:
        out_prefix = output_dir / f"{prefix}_{key}"
        plot_single_panel(
            alpha_c=alpha_c,
            alpha_m=alpha_m,
            panel=panels[key],
            title=title,
            cbar_label=cbar_label,
            out_prefix=out_prefix,
            cmap=args.cmap,
            levels=args.levels,
            use_quantile_clims=args.use_quantile_clims,
            dpi=args.dpi,
            no_pdf=args.no_pdf,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
