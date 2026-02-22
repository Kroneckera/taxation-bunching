#!/usr/bin/env python3
"""
Generate Figure-7-style bunching diagnostics from a solver solution.

Outputs (two separate files):
1. Hessian/Jacobian-based bunching metric: log10(|det J_{x~}| + 1e-12)
2. Euler residual bunching metric:         log10(|R_EL| + 1e-12)

Both outputs are plotted in alpha-space:
  x-axis: alpha_c (Cognitive)
  y-axis: alpha_m (Manual)

This script uses the same formulas as `src/BunchingDetection.jl`:
- Jacobian determinant detector
- Euler-Lagrange residual with lambda estimated from interior, non-bunching,
  sufficiently dense grid points.

Usage examples:
  python frontend/plot/plot_figure7_bunching.py \
    --solution-file tutorials/runs/psd_n100_empirical_g0_z/solutions/solver/solver_empirical_gamma0_N100.jld2 \
    --npz-path data/price_grid_with_z_N100.npz \
    --output-dir figures/paper --prefix figure7_empirical_n100_g0_bunching

  python frontend/plot/plot_figure7_bunching.py \
    --solution-file tutorials/runs/psd_n100_empirical_g1_z/solutions/solver/solver_empirical_gamma1_N100.jld2 \
    --npz-path data/price_grid_with_z_N100.npz \
    --output-dir figures/paper --prefix figure7_empirical_n100_g1_bunching \
    --hessian-vmin -10 --hessian-vmax 8 --euler-vmin -1.5 --euler-vmax 1.5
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
from matplotlib import colors as mcolors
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
            "axes.titlesize": 16,
            "axes.labelsize": 14,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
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
    """
    Load selected solver arrays from a .jld2 solution via a Julia one-shot.
    """
    with tempfile.TemporaryDirectory(prefix="fig7_solution_") as tmpdir:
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


def diff_operator(arr: np.ndarray, axis: int) -> np.ndarray:
    """
    Match `diff_operator` in `src/utilities.jl`:
    forward difference at lower boundary, backward at upper boundary,
    centered difference in the interior.
    """
    out = np.zeros_like(arr, dtype=float)
    slicer = [slice(None)] * arr.ndim

    s0 = slicer.copy()
    s1 = slicer.copy()
    s0[axis] = 0
    s1[axis] = 1
    out[tuple(s0)] = arr[tuple(s1)] - arr[tuple(s0)]

    sn = slicer.copy()
    snm1 = slicer.copy()
    sn[axis] = arr.shape[axis] - 1
    snm1[axis] = arr.shape[axis] - 2
    out[tuple(sn)] = arr[tuple(sn)] - arr[tuple(snm1)]

    for i in range(1, arr.shape[axis] - 1):
        sp = slicer.copy()
        sm = slicer.copy()
        sc = slicer.copy()
        sp[axis] = i + 1
        sm[axis] = i - 1
        sc[axis] = i
        out[tuple(sc)] = 0.5 * (arr[tuple(sp)] - arr[tuple(sm)])

    return out


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    idx = np.argsort(values)
    vals = values[idx]
    w = weights[idx]
    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    total = float(np.sum(w))
    if total <= 0.0:
        return float(np.median(vals))
    csum = np.cumsum(w)
    k = int(np.searchsorted(csum, 0.5 * total, side="left"))
    k = min(max(k, 0), vals.size - 1)
    return float(vals[k])


def compute_bunching_metrics(
    c_tilde: np.ndarray,
    xc_tilde: np.ndarray,
    xm_tilde: np.ndarray,
    z: np.ndarray,
    pc: np.ndarray,
    pm: np.ndarray,
    Pi: np.ndarray,
    rho_effort: float,
    gamma: float,
    det_threshold: float,
    density_q: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Return:
      logdet_log10: log10(|det J| + 1e-12)
      el_log10:     log10(|R_EL| + 1e-12)
      lambda_hat:   estimated EL multiplier
    """
    if c_tilde.shape != xc_tilde.shape or c_tilde.shape != xm_tilde.shape:
        raise ValueError("c, xc, xm must have same shape.")
    if z.shape != c_tilde.shape or Pi.shape != c_tilde.shape:
        raise ValueError("z and Pi must match c shape.")
    n = c_tilde.shape[0]
    if c_tilde.shape[0] != c_tilde.shape[1]:
        raise ValueError("Only square N x N grids are supported.")
    if pc.size != n or pm.size != n:
        raise ValueError("pc/pm sizes must match grid size.")

    dpc = float(pc[1] - pc[0])
    dpm = float(pm[1] - pm[0])

    d_xc_dpc = diff_operator(xc_tilde, axis=0) / dpc
    d_xc_dpm = diff_operator(xc_tilde, axis=1) / dpm
    d_xm_dpc = diff_operator(xm_tilde, axis=0) / dpc
    d_xm_dpm = diff_operator(xm_tilde, axis=1) / dpm
    det_j = d_xc_dpc * d_xm_dpm - d_xc_dpm * d_xm_dpc
    logdet_log10 = np.log10(np.abs(det_j) + 1e-12)

    if np.isclose(gamma, 0.0, atol=1e-8):
        c_prime = np.ones_like(c_tilde)
    elif np.isclose(gamma, 1.0, atol=1e-8):
        c_prime = np.exp(c_tilde)
    else:
        base = (1.0 - gamma) * c_tilde + 1.0
        exponent = gamma / (1.0 - gamma)
        c_prime = np.where(base > 0.0, np.power(base, exponent), np.nan)

    zeta = 2.0 / rho_effort
    xprime_c = -0.5 * zeta * np.power(np.clip(xc_tilde, 0.0, None) + 1e-12, zeta - 1.0)
    xprime_m = -0.5 * zeta * np.power(np.clip(xm_tilde, 0.0, None) + 1e-12, zeta - 1.0)

    cell_area = dpc * dpm
    total_mass = float(np.sum(Pi) * cell_area)
    if total_mass <= 0.0:
        raise ValueError("Non-positive Pi total mass.")
    pi_density = Pi / total_mass

    pc_grid = np.repeat(pc[:, None], n, axis=1)
    pm_grid = np.repeat(pm[None, :], n, axis=0)
    f_c = pi_density * (pc_grid * c_prime + z * xprime_c)
    f_m = pi_density * (pm_grid * c_prime + z * xprime_m)

    div_f = diff_operator(f_c, axis=0) / dpc + diff_operator(f_m, axis=1) / dpm

    lambda_hat_field = c_prime + div_f / (pi_density + 1e-14)
    interior = np.ones((n, n), dtype=bool)
    interior[0, :] = False
    interior[-1, :] = False
    interior[:, 0] = False
    interior[:, -1] = False

    mask = interior.copy()
    mask &= np.isfinite(logdet_log10)
    mask &= logdet_log10 > det_threshold
    pi_cut = float(np.quantile(pi_density[np.isfinite(pi_density)], density_q))
    mask &= pi_density >= pi_cut

    vals = lambda_hat_field[mask]
    weights = (pi_density[mask] * cell_area).astype(float)
    finite = np.isfinite(vals) & np.isfinite(weights) & (weights > 0.0)
    vals = vals[finite].astype(float)
    weights = weights[finite].astype(float)

    if vals.size < 10:
        interior_vals = lambda_hat_field[1:-1, 1:-1]
        lambda_hat = float(np.nanmedian(interior_vals))
    else:
        lambda_hat = weighted_median(vals, weights)

    residual = pi_density * (c_prime - lambda_hat) + div_f
    residual[0, :] = np.nan
    residual[-1, :] = np.nan
    residual[:, 0] = np.nan
    residual[:, -1] = np.nan
    el_log10 = np.log10(np.abs(residual) + 1e-12)
    return logdet_log10, el_log10, lambda_hat


def build_alpha_axes(p: np.ndarray, rho: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    kappa = 1.0 / (2.0 * rho)
    pc = np.asarray(p[0, :, 0], dtype=float)
    pm = np.asarray(p[1, 0, :], dtype=float)
    alpha_c = (kappa / pc) ** (1.0 / rho)
    alpha_m = (kappa / pm) ** (1.0 / rho)
    order_c = np.argsort(alpha_c)
    order_m = np.argsort(alpha_m)
    return alpha_c[order_c], alpha_m[order_m], order_c, order_m


def reorder_to_alpha(
    mat: np.ndarray, order_c: np.ndarray, order_m: np.ndarray
) -> np.ndarray:
    # input shape expected (N_c, N_m), output (N_m, N_c) for plotting (y,x)
    return mat[order_c, :][:, order_m].T


def centers_to_edges(x: np.ndarray) -> np.ndarray:
    if x.ndim != 1 or x.size < 2:
        raise ValueError("Need at least two center points to build edges.")
    edges = np.empty(x.size + 1, dtype=float)
    edges[1:-1] = 0.5 * (x[:-1] + x[1:])
    edges[0] = x[0] - 0.5 * (x[1] - x[0])
    edges[-1] = x[-1] + 0.5 * (x[-1] - x[-2])
    return edges


def plot_figure7(
    alpha_c: np.ndarray,
    alpha_m: np.ndarray,
    hessian_panel: np.ndarray,
    euler_panel: np.ndarray,
    output_prefix: Path,
    cmap: str,
    levels: int,
    hessian_vmin: float,
    hessian_vmax: float,
    euler_vmin: float,
    euler_vmax: float,
    dpi: int,
    no_pdf: bool,
) -> None:
    x_edges = centers_to_edges(alpha_c)
    y_edges = centers_to_edges(alpha_m)

    if levels < 2:
        raise ValueError("levels must be >= 2")

    def _save_single(
        panel: np.ndarray,
        vmin: float,
        vmax: float,
        cbar_label: str,
        stem_suffix: str,
    ) -> None:
        cmap_obj = plt.get_cmap(cmap, levels)
        boundaries = np.linspace(vmin, vmax, levels + 1)
        norm = mcolors.BoundaryNorm(boundaries=boundaries, ncolors=cmap_obj.N, clip=True)

        fig, ax = plt.subplots(1, 1, figsize=(5.2, 4.5))
        hm = ax.pcolormesh(
            x_edges,
            y_edges,
            panel,
            cmap=cmap_obj,
            norm=norm,
            shading="flat",
        )
        ax.set_xlabel("Cognitive")
        ax.set_ylabel("Manual")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(alpha_c.min(), alpha_c.max())
        ax.set_ylim(alpha_m.min(), alpha_m.max())
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        cbar = fig.colorbar(hm, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label(cbar_label)
        cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        fig.tight_layout(pad=0.1)

        out_base = Path(f"{output_prefix}_{stem_suffix}")
        png_path = out_base.with_suffix(".png")
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.0)
        print(f"Saved: {png_path}")
        if not no_pdf:
            pdf_path = out_base.with_suffix(".pdf")
            fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.0)
            print(f"Saved: {pdf_path}")
        plt.close(fig)

    _save_single(
        panel=hessian_panel,
        vmin=hessian_vmin,
        vmax=hessian_vmax,
        cbar_label=r"$\log_{10}|\det J_{\tilde{x}}|$",
        stem_suffix="hessian",
    )
    _save_single(
        panel=euler_panel,
        vmin=euler_vmin,
        vmax=euler_vmax,
        cbar_label=r"$\log_{10}|R_{\mathrm{EL}}|$",
        stem_suffix="euler",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate Figure-7-style bunching heatmaps in two separate files "
            "(Hessian/Jacobian and Euler log10 violation) from a solver solution."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python frontend/plot/plot_figure7_bunching.py \
    --solution-file tutorials/runs/psd_n100_empirical_g0_z/solutions/solver/solver_empirical_gamma0_N100.jld2 \
    --npz-path data/price_grid_with_z_N100.npz \
    --output-dir figures/paper --prefix figure7_empirical_n100_g0_bunching
  # writes:
  #   figure7_empirical_n100_g0_bunching_hessian.(png|pdf)
  #   figure7_empirical_n100_g0_bunching_euler.(png|pdf)

  python frontend/plot/plot_figure7_bunching.py \
    --solution-file tutorials/runs/psd_n100_empirical_g1_z/solutions/solver/solver_empirical_gamma1_N100.jld2 \
    --npz-path data/price_grid_with_z_N100.npz \
    --output-dir figures/paper --prefix figure7_empirical_n100_g1_bunching \
    --hessian-vmin -10 --hessian-vmax 8 --euler-vmin -1.5 --euler-vmax 1.5 \
    --levels 30
""",
    )
    parser.add_argument("--solution-file", required=True, type=str, help="Path to solver .jld2 file.")
    parser.add_argument("--npz-path", required=True, type=str, help="Path to empirical price-grid NPZ file.")
    parser.add_argument("--rho", type=float, default=2.8, help="CES rho (default: 2.8).")
    parser.add_argument("--det-threshold", type=float, default=-6.0, help="Threshold for non-bunching mask in lambda estimation (default: -6).")
    parser.add_argument("--density-q", type=float, default=0.2, help="Pi-density quantile cutoff for lambda estimation (default: 0.2).")
    parser.add_argument("--output-dir", type=str, default="figures/paper", help="Output directory (default: figures/paper).")
    parser.add_argument("--prefix", type=str, default=None, help="Output prefix. Default: <solution_stem>_figure7_bunching.")
    parser.add_argument("--cmap", type=str, default="plasma", help="Colormap for both panels (default: plasma).")
    parser.add_argument(
        "--levels",
        type=int,
        default=30,
        help="Number of discrete color levels for heatmaps (default: 30).",
    )
    parser.add_argument("--hessian-vmin", type=float, default=-10.0, help="Left panel min (default: -10).")
    parser.add_argument("--hessian-vmax", type=float, default=8.0, help="Left panel max (default: 8).")
    parser.add_argument("--euler-vmin", type=float, default=-1.5, help="Right panel min (default: -1.5).")
    parser.add_argument("--euler-vmax", type=float, default=1.5, help="Right panel max (default: 1.5).")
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

    if args.hessian_vmax <= args.hessian_vmin:
        print("Error: --hessian-vmax must be > --hessian-vmin")
        return 1
    if args.euler_vmax <= args.euler_vmin:
        print("Error: --euler-vmax must be > --euler-vmin")
        return 1
    if args.levels < 2:
        print("Error: --levels must be >= 2")
        return 1

    solution_path = Path(args.solution_file)
    if not solution_path.exists():
        print(f"Error: solution file not found: {solution_path}")
        return 1
    npz_path = Path(args.npz_path)
    if not npz_path.exists():
        print(f"Error: npz file not found: {npz_path}")
        return 1

    apply_plot_style()

    arrays = load_solution_arrays(
        solution_path,
        julia_cmd=args.julia_cmd,
        julia_project=args.julia_project,
    )
    npz = np.load(npz_path)
    required = ["pc", "pm", "Pi"]
    missing = [k for k in required if k not in npz]
    if missing:
        print(f"Error: NPZ missing keys: {missing}")
        return 1

    pc = np.asarray(npz["pc"], dtype=float).reshape(-1)
    pm = np.asarray(npz["pm"], dtype=float).reshape(-1)
    pi = np.asarray(npz["Pi"], dtype=float)
    c_tilde = np.asarray(arrays["c"], dtype=float)
    xc_tilde = np.asarray(arrays["xc"], dtype=float)
    xm_tilde = np.asarray(arrays["xm"], dtype=float)
    z = np.asarray(arrays["z"], dtype=float)
    gamma = float(arrays["gamma"])

    logdet, el_log10, lambda_hat = compute_bunching_metrics(
        c_tilde=c_tilde,
        xc_tilde=xc_tilde,
        xm_tilde=xm_tilde,
        z=z,
        pc=pc,
        pm=pm,
        Pi=pi,
        rho_effort=float(args.rho),
        gamma=gamma,
        det_threshold=float(args.det_threshold),
        density_q=float(args.density_q),
    )

    alpha_c, alpha_m, order_c, order_m = build_alpha_axes(arrays["p"], float(args.rho))
    h_panel = reorder_to_alpha(logdet, order_c, order_m)
    e_panel = reorder_to_alpha(el_log10, order_c, order_m)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix if args.prefix else f"{solution_path.stem}_figure7_bunching"
    out_prefix = output_dir / prefix

    plot_figure7(
        alpha_c=alpha_c,
        alpha_m=alpha_m,
        hessian_panel=h_panel,
        euler_panel=e_panel,
        output_prefix=out_prefix,
        cmap=args.cmap,
        levels=int(args.levels),
        hessian_vmin=float(args.hessian_vmin),
        hessian_vmax=float(args.hessian_vmax),
        euler_vmin=float(args.euler_vmin),
        euler_vmax=float(args.euler_vmax),
        dpi=int(args.dpi),
        no_pdf=bool(args.no_pdf),
    )
    print(f"Estimated lambda (EL): {lambda_hat:.8f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
