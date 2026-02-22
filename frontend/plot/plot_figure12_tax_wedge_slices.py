#!/usr/bin/env python3
"""
Generate Figure-12-style tax wedge slice plots from a solver solution.

This script writes two separate files:
1. Manual wedge slices:    tau_m(alpha_m) for fixed alpha_c groups
2. Cognitive wedge slices: tau_c(alpha_c) for fixed alpha_m groups

Window controls:
- --ac-min, --ac-max for cognitive skill axis
- --am-min, --am-max for manual skill axis
- --extend-upper to extend the axis to the requested upper bound (if requested bound is above the grid max but within bounds)
- If max bounds are omitted, `--a-max` is used (default: 1.0)

Defaults mimic the paper Figure 12 groups:
- alpha_c targets for manual-wedge panel: 0.60, 0.80, 1.00
- alpha_m targets for cognitive-wedge panel: 0.60, 0.80, 1.00

Usage examples:
  python frontend/plot/plot_figure12_tax_wedge_slices.py \
    --solution-file tutorials/runs/psd_n100_empirical_g1_z/solutions/solver/solver_empirical_gamma1_N100.jld2 \
    --output-dir figures/paper --prefix figure12_empirical_n100_g1

  python frontend/plot/plot_figure12_tax_wedge_slices.py \
    --solution-file tutorials/runs/psd_n100_empirical_g0_z/solutions/solver/solver_empirical_gamma0_N100.jld2 \
    --ac-min 0.58 --ac-max 1.0 --am-min 0.58 --am-max 1.0 \
    --output-dir figures/paper --prefix figure12_empirical_n100_g0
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
from matplotlib.ticker import FormatStrFormatter
from scipy.interpolate import RegularGridInterpolator


def parse_optional_float(value: str | None) -> float | None:
    if value is None:
        return None
    s = str(value).strip().lower()
    if s in {"", "none", "null"}:
        return None
    return float(s)


def parse_float_list(value: str) -> list[float]:
    vals = []
    for piece in value.split(","):
        s = piece.strip()
        if not s:
            continue
        vals.append(float(s))
    if not vals:
        raise argparse.ArgumentTypeError("Expected at least one numeric target.")
    return vals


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
            "lines.linewidth": 1.7,
            "legend.fontsize": 10,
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
    with tempfile.TemporaryDirectory(prefix="fig12_solution_") as tmpdir:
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
    a_max: float,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    ac_lo = float(np.min(alpha_c)) if ac_min is None else float(ac_min)
    ac_hi = float(a_max) if ac_max is None else float(ac_max)
    am_lo = float(np.min(alpha_m)) if am_min is None else float(am_min)
    am_hi = float(a_max) if am_max is None else float(am_max)

    ac_lo = max(ac_lo, float(np.min(alpha_c)))
    ac_hi = min(ac_hi, float(np.max(alpha_c)))
    am_lo = max(am_lo, float(np.min(alpha_m)))
    am_hi = min(am_hi, float(np.max(alpha_m)))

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


def style_for_idx(i: int) -> Tuple[str, str]:
    line_styles = [":", "--", "-.", "-"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    return line_styles[i % len(line_styles)], colors[i % len(colors)]


def plot_manual_slices(
    alpha_c: np.ndarray,
    alpha_m: np.ndarray,
    tau_m_cm: np.ndarray,
    ac_targets: list[float],
    am_bounds: Tuple[float, float],
    out_prefix: Path,
    dpi: int,
    no_pdf: bool,
) -> None:
    interp = RegularGridInterpolator((alpha_c, alpha_m), tau_m_cm, bounds_error=False, fill_value=np.nan)
    x = np.linspace(am_bounds[0], am_bounds[1], 250)

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for i, ac in enumerate(ac_targets):
        points = np.column_stack([np.full_like(x, ac), x])
        y = interp(points)
        y = np.clip(y, 0.0, 1.0)
        ls, color = style_for_idx(i)
        ax.plot(x, y, linestyle=ls, color=color, label=rf"$\alpha_c = {ac:.2f}$")

    ax.set_xlabel(r"Manual skill $\alpha_m$")
    ax.set_ylabel(r"Manual $\tau_m$")
    ax.set_title("Manual Tax Wedge")
    ax.set_xlim(am_bounds[0], am_bounds[1])
    ax.set_ylim(0.0, 1.0)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.grid(False)
    ax.legend(loc="upper right", frameon=False, ncol=1)
    fig.tight_layout(pad=0.1)

    png_path = out_prefix.with_suffix(".png")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.0)
    print(f"Saved: {png_path}")
    if not no_pdf:
        pdf_path = out_prefix.with_suffix(".pdf")
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.0)
        print(f"Saved: {pdf_path}")
    plt.close(fig)


def plot_cognitive_slices(
    alpha_c: np.ndarray,
    alpha_m: np.ndarray,
    tau_c_cm: np.ndarray,
    am_targets: list[float],
    ac_bounds: Tuple[float, float],
    out_prefix: Path,
    dpi: int,
    no_pdf: bool,
) -> None:
    interp = RegularGridInterpolator((alpha_c, alpha_m), tau_c_cm, bounds_error=False, fill_value=np.nan)
    x = np.linspace(ac_bounds[0], ac_bounds[1], 250)

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for i, am in enumerate(am_targets):
        points = np.column_stack([x, np.full_like(x, am)])
        y = interp(points)
        y = np.clip(y, 0.0, 1.0)
        ls, color = style_for_idx(i)
        ax.plot(x, y, linestyle=ls, color=color, label=rf"$\alpha_m = {am:.2f}$")

    ax.set_xlabel(r"Cognitive skill $\alpha_c$")
    ax.set_ylabel(r"Cognitive $\tau_c$")
    ax.set_title("Cognitive Tax Wedge")
    ax.set_xlim(ac_bounds[0], ac_bounds[1])
    ax.set_ylim(0.0, 1.0)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.grid(False)
    ax.legend(loc="upper right", frameon=False, ncol=1)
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
        description="Generate Figure-12-style manual/cognitive tax wedge slice plots in two files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python frontend/plot/plot_figure12_tax_wedge_slices.py \
    --solution-file tutorials/runs/psd_n100_empirical_g1_z/solutions/solver/solver_empirical_gamma1_N100.jld2 \
    --output-dir figures/paper --prefix figure12_empirical_n100_g1

  python frontend/plot/plot_figure12_tax_wedge_slices.py \
    --solution-file tutorials/runs/psd_n100_empirical_g0_z/solutions/solver/solver_empirical_gamma0_N100.jld2 \
    --ac-min 0.58 --ac-max 1.0 --am-min 0.58 --am-max 1.0 \
    --output-dir figures/paper --prefix figure12_empirical_n100_g0
""",
    )
    parser.add_argument("--solution-file", required=True, type=str, help="Path to solver .jld2 file.")
    parser.add_argument("--rho", type=float, default=2.8, help="CES rho (default: 2.8).")
    parser.add_argument("--ac-targets", type=parse_float_list, default=[0.60, 0.80, 1.00], help="Comma-separated alpha_c groups for manual-wedge panel.")
    parser.add_argument("--am-targets", type=parse_float_list, default=[0.60, 0.80, 1.00], help="Comma-separated alpha_m groups for cognitive-wedge panel.")
    parser.add_argument("--ac-min", type=parse_optional_float, default=None, help="Lower bound for alpha_c. Use 'none' for auto.")
    parser.add_argument("--ac-max", type=parse_optional_float, default=None, help="Upper bound for alpha_c. Use 'none' to fall back to --a-max.")
    parser.add_argument("--am-min", type=parse_optional_float, default=None, help="Lower bound for alpha_m. Use 'none' for auto.")
    parser.add_argument("--am-max", type=parse_optional_float, default=None, help="Upper bound for alpha_m. Use 'none' to fall back to --a-max.")
    parser.add_argument("--a-max", type=float, default=1.0, help="Fallback upper bound if --ac-max/--am-max are omitted (default: 1.0).")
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
    parser.add_argument("--prefix", type=str, default=None, help="Output prefix. Default: <solution_stem>_figure12.")
    parser.add_argument("--dpi", type=int, default=300, help="PNG DPI (default: 300).")
    parser.add_argument("--no-pdf", action="store_true", help="Write PNG only.")
    parser.add_argument("--no-show", action="store_true", help="Accepted for CLI compatibility; plots are saved only.")
    args = parser.parse_args()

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

    rho = float(args.rho)
    kappa = 1.0 / (2.0 * rho)
    alpha_c_raw = np.asarray((kappa / arrays["p"][0, :, 0]) ** (1.0 / rho), dtype=float)
    alpha_m_raw = np.asarray((kappa / arrays["p"][1, 0, :]) ** (1.0 / rho), dtype=float)
    tau_c, tau_m = compute_tax_wedges(
        xc_tilde=np.asarray(arrays["xc"], dtype=float),
        xm_tilde=np.asarray(arrays["xm"], dtype=float),
        z=np.asarray(arrays["z"], dtype=float),
        alpha_c=alpha_c_raw,
        alpha_m=alpha_m_raw,
        rho=rho,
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
        a_max=float(args.a_max),
    )

    ac_targets = [float(x) for x in args.ac_targets if ac_bounds[0] <= float(x) <= ac_bounds[1]]
    am_targets = [float(x) for x in args.am_targets if am_bounds[0] <= float(x) <= am_bounds[1]]
    if not ac_targets:
        print("Error: no valid --ac-targets inside selected cognitive window.")
        return 1
    if not am_targets:
        print("Error: no valid --am-targets inside selected manual window.")
        return 1

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix if args.prefix else f"{solution_path.stem}_figure12"

    if args.extend_upper:
        alpha_c, tau_c_sorted = append_extrapolated_axis(
            axis=alpha_c,
            panel=tau_c_sorted,
            requested_upper=ac_bounds[1],
            axis_is_rows=True,
            clip_min=0.0,
            clip_max=1.0,
        )
        alpha_c, tau_m_sorted = append_extrapolated_axis(
            axis=alpha_c,
            panel=tau_m_sorted,
            requested_upper=ac_bounds[1],
            axis_is_rows=True,
            clip_min=0.0,
            clip_max=1.0,
        )
        am_bounds_axis, tau_m_sorted = append_extrapolated_axis(
            axis=alpha_m,
            panel=tau_m_sorted,
            requested_upper=am_bounds[1],
            axis_is_rows=False,
            clip_min=0.0,
            clip_max=1.0,
        )
        alpha_m = am_bounds_axis
        alpha_m, tau_c_sorted = append_extrapolated_axis(
            axis=alpha_m,
            panel=tau_c_sorted,
            requested_upper=am_bounds[1],
            axis_is_rows=False,
            clip_min=0.0,
            clip_max=1.0,
        )

    plot_manual_slices(
        alpha_c=alpha_c,
        alpha_m=alpha_m,
        tau_m_cm=tau_m_sorted,
        ac_targets=ac_targets,
        am_bounds=am_bounds,
        out_prefix=output_dir / f"{prefix}_manual_tax_wedge",
        dpi=int(args.dpi),
        no_pdf=bool(args.no_pdf),
    )
    plot_cognitive_slices(
        alpha_c=alpha_c,
        alpha_m=alpha_m,
        tau_c_cm=tau_c_sorted,
        am_targets=am_targets,
        ac_bounds=ac_bounds,
        out_prefix=output_dir / f"{prefix}_cognitive_tax_wedge",
        dpi=int(args.dpi),
        no_pdf=bool(args.no_pdf),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
