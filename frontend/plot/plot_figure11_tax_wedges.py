#!/usr/bin/env python3
"""
Generate Figure-11-style tax wedge contour plots from a solver solution.

This script writes two separate files:
1. Manual tax wedge contour:    tau_m(alpha_c, alpha_m)
2. Cognitive tax wedge contour: tau_c(alpha_c, alpha_m)

The tax wedges are plotted on levels (NOT log scale), matching Figure 11.

Window controls:
- --ac-min, --ac-max for cognitive skill axis
- --am-min, --am-max for manual skill axis
- --extend-upper to extend the axis to the requested upper bound (if requested bound is above the grid max but within bounds)
- If max bounds are omitted, full available alpha range is used.

Usage examples:
  python frontend/plot/plot_figure11_tax_wedges.py \
    --solution-file tutorials/runs/psd_n100_empirical_g1_z/solutions/solver/solver_empirical_gamma1_N100.jld2 \
    --output-dir figures/paper --prefix figure11_empirical_n100_g1

  python frontend/plot/plot_figure11_tax_wedges.py \
    --solution-file tutorials/runs/psd_n100_empirical_g0_z/solutions/solver/solver_empirical_gamma0_N100.jld2 \
    --ac-min 0.58 --ac-max 1.0 --am-min 0.58 --am-max 1.0 \
    --output-dir figures/paper --prefix figure11_empirical_n100_g0
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


def parse_optional_float(value: str | None) -> float | None:
    if value is None:
        return None
    s = str(value).strip().lower()
    if s in {"", "none", "null"}:
        return None
    return float(s)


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
            "axes.titlesize": 16,
            "axes.labelsize": 14,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "lines.linewidth": 1.5,
        }
    )


def _julia_literal(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace('"', '\\"')


def load_solution_arrays(
    solution_path: Path,
    *,
    julia_cmd: str = "julia",
    julia_project: str = ".",
) -> Dict[str, np.ndarray]:
    with tempfile.TemporaryDirectory(prefix="fig11_solution_") as tmpdir:
        tmp_npz = Path(tmpdir) / "solution_arrays.npz"
        julia_code = f"""
using JLD2, NPZ
path = "{_julia_literal(solution_path.resolve())}"
obj = load(path)["single_stored_object"]
f = getfield(obj, 1)
p  = Array{{Float64,3}}(f[1])
z  = Array{{Float64,2}}(f[6])
xc = Array{{Float64,2}}(f[8])
xm = Array{{Float64,2}}(f[9])
NPZ.npzwrite("{_julia_literal(tmp_npz)}", Dict(
    "p" => p, "z" => z, "xc" => xc, "xm" => xm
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


def build_alpha_axes(p: np.ndarray, rho: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    kappa = 1.0 / (2.0 * rho)
    pc = np.asarray(p[0, :, 0], dtype=float)
    pm = np.asarray(p[1, 0, :], dtype=float)
    alpha_c = (kappa / pc) ** (1.0 / rho)
    alpha_m = (kappa / pm) ** (1.0 / rho)
    order_c = np.argsort(alpha_c)
    order_m = np.argsort(alpha_m)
    return alpha_c[order_c], alpha_m[order_m], order_c, order_m


def compute_tax_wedges(
    xc_tilde: np.ndarray,
    xm_tilde: np.ndarray,
    z: np.ndarray,
    alpha_c: np.ndarray,
    alpha_m: np.ndarray,
    rho: float,
) -> Tuple[np.ndarray, np.ndarray]:
    n = xc_tilde.shape[0]
    if xc_tilde.shape != xm_tilde.shape or xc_tilde.shape != z.shape:
        raise ValueError("xc, xm, and z must have identical shape.")
    if xc_tilde.shape[0] != xc_tilde.shape[1]:
        raise ValueError("Only square N x N grids are supported.")
    if alpha_c.size != n or alpha_m.size != n:
        raise ValueError("alpha_c and alpha_m lengths must match grid dimension.")

    eps = 1e-12
    xc = np.power(np.clip(xc_tilde, 0.0, None), 1.0 / rho)
    xm = np.power(np.clip(xm_tilde, 0.0, None), 1.0 / rho)

    alpha_c_grid = np.repeat(alpha_c[:, None], n, axis=1)
    alpha_m_grid = np.repeat(alpha_m[None, :], n, axis=0)

    one_minus_tau_c = 0.5 * np.power(xc + eps, rho - 2.0) / (z * np.power(alpha_c_grid, rho) + eps)
    one_minus_tau_m = 0.5 * np.power(xm + eps, rho - 2.0) / (z * np.power(alpha_m_grid, rho) + eps)

    tau_c = np.clip(1.0 - one_minus_tau_c, 0.0, 1.0)
    tau_m = np.clip(1.0 - one_minus_tau_m, 0.0, 1.0)
    return tau_c, tau_m


def resolve_bounds(
    alpha_c: np.ndarray,
    alpha_m: np.ndarray,
    ac_min: float | None,
    ac_max: float | None,
    am_min: float | None,
    am_max: float | None,
    a_max: float | None,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    ac_lo = float(np.min(alpha_c)) if ac_min is None else float(ac_min)
    ac_hi = float(np.max(alpha_c)) if ac_max is None else float(ac_max)
    am_lo = float(np.min(alpha_m)) if am_min is None else float(am_min)
    am_hi = float(np.max(alpha_m)) if am_max is None else float(am_max)

    alpha_c_min = float(np.min(alpha_c))
    alpha_c_max = float(np.max(alpha_c))
    alpha_m_min = float(np.min(alpha_m))
    alpha_m_max = float(np.max(alpha_m))

    if a_max is not None:
        a_max = float(a_max)
        ac_hi = min(ac_hi, a_max)
        am_hi = min(am_hi, a_max)

    ac_lo = max(ac_lo, alpha_c_min)
    ac_hi = min(ac_hi, alpha_c_max)
    am_lo = max(am_lo, alpha_m_min)
    am_hi = min(am_hi, alpha_m_max)

    if ac_hi <= ac_lo:
        raise ValueError(f"Invalid cognitive bounds after clipping: [{ac_lo}, {ac_hi}]")
    if am_hi <= am_lo:
        raise ValueError(f"Invalid manual bounds after clipping: [{am_lo}, {am_hi}]")
    return (ac_lo, ac_hi), (am_lo, am_hi)


def append_extrapolated_axis(
    axis: np.ndarray,
    panel: np.ndarray,
    requested_upper: float,
    *,
    axis_is_rows: bool,
    clip_min: float,
    clip_max: float,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(axis) < 2 or requested_upper <= axis[-1]:
        return axis, panel

    step = float(axis[-1] - axis[-2])
    if abs(step) < 1e-14:
        return axis, panel

    if axis_is_rows:
        slope = (panel[-1, :] - panel[-2, :]) / step
        new_row = panel[-1, :] + slope * (requested_upper - axis[-1])
        new_row = np.clip(new_row, clip_min, clip_max)
        panel = np.vstack([panel, new_row[None, :]])
    else:
        slope = (panel[:, -1] - panel[:, -2]) / step
        new_col = panel[:, -1] + slope * (requested_upper - axis[-1])
        new_col = np.clip(new_col, clip_min, clip_max)
        panel = np.hstack([panel, new_col[:, None]])

    axis = np.append(axis, requested_upper)
    return axis, panel


def plot_contour(
    alpha_c: np.ndarray,
    alpha_m: np.ndarray,
    panel_cm: np.ndarray,
    title: str,
    cbar_label: str,
    out_prefix: Path,
    ac_bounds: Tuple[float, float],
    am_bounds: Tuple[float, float],
    levels: int,
    cmap: str,
    log_scale: bool,
    dpi: int,
    extend_upper: bool,
    no_pdf: bool,
) -> None:
    mask_c = (alpha_c >= ac_bounds[0]) & (alpha_c <= ac_bounds[1])
    mask_m = (alpha_m >= am_bounds[0]) & (alpha_m <= am_bounds[1])
    if int(np.sum(mask_c)) < 2 or int(np.sum(mask_m)) < 2:
        raise ValueError("Plot window leaves fewer than two grid points in one axis.")

    ac = alpha_c[mask_c]
    am = alpha_m[mask_m]
    panel = panel_cm[np.ix_(mask_c, mask_m)]

    if extend_upper:
        ac, panel = append_extrapolated_axis(
            axis=ac,
            panel=panel,
            requested_upper=ac_bounds[1],
            axis_is_rows=True,
            clip_min=0.0,
            clip_max=1.0,
        )
        am, panel = append_extrapolated_axis(
            axis=am,
            panel=panel,
            requested_upper=am_bounds[1],
            axis_is_rows=False,
            clip_min=0.0,
            clip_max=1.0,
        )

    zplot = panel.T  # rows->alpha_m, cols->alpha_c

    if log_scale:
        eps = 1e-12
        zplot = np.log10(np.clip(zplot, eps, None))
        zplot = np.maximum(zplot, -3.0)
        cbar_label = rf"$\log_{{10}}({cbar_label})$"
        vmin = float(np.nanmin(zplot))
        vmax = float(np.nanmax(zplot))
    else:
        vmin = 0.0
        vmax = 1.0

    level_vals = np.linspace(vmin, vmax, levels)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    cf = ax.contourf(ac, am, zplot, levels=level_vals, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.contour(ac, am, zplot, levels=level_vals, colors="white", linewidths=0.25, alpha=0.22)

    ax.set_xlabel("Cognitive")
    ax.set_ylabel("Manual")
    ax.set_title(title)
    ax.set_xlim(ac_bounds[0], ac_bounds[1])
    ax.set_ylim(am_bounds[0], am_bounds[1])
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)

    cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label)

    fig.tight_layout(pad=0.1)
    png_path = out_prefix.with_suffix(".png")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.0)
    print(f"Saved: {png_path}")
    if not no_pdf:
        pdf_path = out_prefix.with_suffix(".pdf")
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.0)
        print(f"Saved: {pdf_path}")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate Figure-11-style manual and cognitive tax wedge contour plots (levels).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python frontend/plot/plot_figure11_tax_wedges.py \
    --solution-file tutorials/runs/psd_n100_empirical_g1_z/solutions/solver/solver_empirical_gamma1_N100.jld2 \
    --output-dir figures/paper --prefix figure11_empirical_n100_g1

  python frontend/plot/plot_figure11_tax_wedges.py \
    --solution-file tutorials/runs/psd_n100_empirical_g0_z/solutions/solver/solver_empirical_gamma0_N100.jld2 \
    --ac-min 0.58 --ac-max 1.0 --am-min 0.58 --am-max 1.0 \
    --output-dir figures/paper --prefix figure11_empirical_n100_g0
""",
    )
    parser.add_argument("--solution-file", required=True, type=str, help="Path to solver .jld2 file.")
    parser.add_argument("--rho", type=float, default=2.8, help="CES rho (default: 2.8).")
    parser.add_argument("--ac-min", type=parse_optional_float, default=None, help="Lower bound for alpha_c. Use 'none' for auto.")
    parser.add_argument("--ac-max", type=parse_optional_float, default=None, help="Upper bound for alpha_c. Use 'none' to fall back to --a-max.")
    parser.add_argument("--am-min", type=parse_optional_float, default=None, help="Lower bound for alpha_m. Use 'none' for auto.")
    parser.add_argument("--am-max", type=parse_optional_float, default=None, help="Upper bound for alpha_m. Use 'none' to fall back to --a-max.")
    parser.add_argument("--a-max", type=parse_optional_float, default=None, help="Optional global upper fallback for --ac-max/--am-max.")
    parser.add_argument("--levels", type=int, default=24, help="Contour levels (default: 24).")
    parser.add_argument("--cmap", type=str, default="plasma", help="Colormap for contour fill (default: plasma).")
    parser.add_argument("--log-scale", action="store_true", help="Plot log10 values of wedges (instead of levels on [0,1]).")
    parser.add_argument("--extend-upper", action="store_true", help="Extrapolate a final point to each requested axis upper bound.")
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
    parser.add_argument("--output-dir", type=str, default="figures/paper", help="Output directory (default: figures/paper).")
    parser.add_argument("--prefix", type=str, default=None, help="Output prefix. Default: <solution_stem>_figure11.")
    parser.add_argument("--dpi", type=int, default=300, help="PNG DPI (default: 300).")
    parser.add_argument("--no-pdf", action="store_true", help="Write PNG only.")
    parser.add_argument("--no-show", action="store_true", help="Accepted for CLI compatibility; plots are saved only.")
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

    tau_c, tau_m = compute_tax_wedges(
        xc_tilde=np.asarray(arrays["xc"], dtype=float),
        xm_tilde=np.asarray(arrays["xm"], dtype=float),
        z=np.asarray(arrays["z"], dtype=float),
        alpha_c=(np.asarray((1.0 / (2.0 * float(args.rho))) / arrays["p"][0, :, 0], dtype=float) ** (1.0 / float(args.rho))),
        alpha_m=(np.asarray((1.0 / (2.0 * float(args.rho))) / arrays["p"][1, 0, :], dtype=float) ** (1.0 / float(args.rho))),
        rho=float(args.rho),
    )
    tau_c_sorted = tau_c[order_c, :][:, order_m]
    tau_m_sorted = tau_m[order_c, :][:, order_m]

    ac_bounds, am_bounds = resolve_bounds(
        alpha_c=alpha_c,
        alpha_m=alpha_m,
        ac_min=args.ac_min,
        ac_max=args.ac_max,
        am_min=args.am_min,
        am_max=args.am_max,
        a_max=None if args.a_max is None else float(args.a_max),
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix if args.prefix else f"{solution_path.stem}_figure11"

    plot_contour(
        alpha_c=alpha_c,
        alpha_m=alpha_m,
        panel_cm=tau_m_sorted,
        title="Manual Tax Wedge",
        cbar_label=r"$\tau_m$",
        out_prefix=output_dir / f"{prefix}_manual_tax_wedge",
        ac_bounds=ac_bounds,
        am_bounds=am_bounds,
        levels=int(args.levels),
        cmap=str(args.cmap),
        log_scale=bool(args.log_scale),
        dpi=int(args.dpi),
        extend_upper=bool(args.extend_upper),
        no_pdf=bool(args.no_pdf),
    )
    plot_contour(
        alpha_c=alpha_c,
        alpha_m=alpha_m,
        panel_cm=tau_c_sorted,
        title="Cognitive Tax Wedge",
        cbar_label=r"$\tau_c$",
        out_prefix=output_dir / f"{prefix}_cognitive_tax_wedge",
        ac_bounds=ac_bounds,
        am_bounds=am_bounds,
        levels=int(args.levels),
        cmap=str(args.cmap),
        log_scale=bool(args.log_scale),
        dpi=int(args.dpi),
        extend_upper=bool(args.extend_upper),
        no_pdf=bool(args.no_pdf),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
