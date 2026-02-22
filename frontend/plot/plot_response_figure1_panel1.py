#!/usr/bin/env python3
"""
Replicate Figure 1 (page 10, response PDF), first subplot only.

This script compares:
1. 2D model solution (scatter)
2. 1D equivalent solution (solid line)

on:
- x-axis: labor earnings y(alpha)
- y-axis: tax level y(alpha) - c(alpha)

The 2D earnings follow the paper expression:
  y(alpha) = 0.5 * z(alpha) * (x_c(alpha)^2 + x_m(alpha)^2)
where x_c, x_m are task levels (not stored transformed variables).

Usage examples:
  python frontend/plot/plot_response_figure1_panel1.py \
    --solution-2d tutorials/runs/psd_n100_empirical_g0_z/solutions/solver/solver_empirical_gamma0_N100.jld2 \
    --solution-1d tutorials/runs/pushforward1d_empirical_n100_g0_z_pk/solutions/solver/solver_1d.jld2 \
    --output-dir figures/paper --prefix response_fig1_panel1_empirical_n100

  python frontend/plot/plot_response_figure1_panel1.py \
    --solution-2d tutorials/runs/psd_n100_empirical_g0_z/solutions/solver/solver_empirical_gamma0_N100.jld2 \
    --solution-1d tutorials/runs/pushforward1d_empirical_n100_g0_z_pk/solutions/solver/solver_1d.jld2 \
    --x-max 40 --y-max 6 --no-pdf
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path
from typing import Dict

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
            "axes.labelsize": 16,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "lines.linewidth": 1.8,
        }
    )


def _julia_literal(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace('"', '\\"')


def _run_julia_extract(
    julia_code: str,
    *,
    julia_cmd: str = "julia",
    julia_project: str = ".",
) -> None:
    completed = subprocess.run(
        [julia_cmd, f"--project={julia_project}", "-e", julia_code],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Failed to extract arrays via Julia.\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}\n"
        )


def load_2d_solution_arrays(
    solution_path: Path,
    *,
    julia_cmd: str = "julia",
    julia_project: str = ".",
) -> Dict[str, np.ndarray]:
    with tempfile.TemporaryDirectory(prefix="response_fig1_2d_") as tmpdir:
        tmp_npz = Path(tmpdir) / "solution_2d_arrays.npz"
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
"""
        _run_julia_extract(julia_code, julia_cmd=julia_cmd, julia_project=julia_project)
        data = np.load(tmp_npz, allow_pickle=True)
        return {k: np.asarray(data[k]) for k in data.files}


def load_1d_solution_arrays(
    solution_path: Path,
    *,
    julia_cmd: str = "julia",
    julia_project: str = ".",
) -> Dict[str, np.ndarray]:
    with tempfile.TemporaryDirectory(prefix="response_fig1_1d_") as tmpdir:
        tmp_npz = Path(tmpdir) / "solution_1d_arrays.npz"
        julia_code = f"""
using JLD2, NPZ
path = "{_julia_literal(solution_path.resolve())}"
d = load(path)
r = if haskey(d, "solver_results")
    d["solver_results"]
elseif haskey(d, "results")
    d["results"]
else
    d
end

function getv(r, key, default=nothing)
    if r isa AbstractDict
        if haskey(r, key)
            return r[key]
        end
        skey = Symbol(key)
        if haskey(r, skey)
            return r[skey]
        end
        return default
    end
    s = Symbol(key)
    return hasproperty(r, s) ? getproperty(r, s) : default
end

p = Float64.(vec(getv(r, "p")))
y = getv(r, "y_levels", nothing)
if y === nothing
    x_stored = getv(r, "x_stored", nothing)
    zeta = getv(r, "zeta", nothing)
    (x_stored === nothing || zeta === nothing) && error("1D file missing y_levels and cannot reconstruct from x_stored,zeta.")
    y = Float64.(vec(x_stored) .^ Float64(zeta))
else
    y = Float64.(vec(y))
end

c_levels = getv(r, "c_levels", nothing)
if c_levels === nothing
    c_stored = getv(r, "c_stored", nothing)
    gamma = Float64(getv(r, "gamma", 0.0))
    c_stored === nothing && error("1D file missing c_levels and c_stored.")
    c_stored = Float64.(vec(c_stored))
    if abs(gamma) < 1e-8
        c_levels = c_stored
    elseif abs(gamma - 1.0) < 1e-8
        c_levels = exp.(c_stored)
    else
        c_levels = (1 .+ (1 - gamma) .* c_stored) .^ (1 / (1 - gamma))
    end
else
    c_levels = Float64.(vec(c_levels))
end

z_assigned = getv(r, "z_assigned", nothing)
if z_assigned === nothing
    z_assigned = ones(length(y))
else
    z_assigned = Float64.(vec(z_assigned))
    if length(z_assigned) != length(y)
        z_assigned = ones(length(y))
    end
end

NPZ.npzwrite("{_julia_literal(tmp_npz)}", Dict(
    "p" => p, "y_levels" => y, "c_levels" => c_levels, "z_assigned" => z_assigned,
    "use_z" => Bool(getv(r, "use_z", false))
))
"""
        _run_julia_extract(julia_code, julia_cmd=julia_cmd, julia_project=julia_project)
        data = np.load(tmp_npz, allow_pickle=True)
        return {k: np.asarray(data[k]) for k in data.files}


def c_tilde_to_levels(c_tilde: np.ndarray, gamma: float) -> np.ndarray:
    if np.isclose(gamma, 0.0, atol=1e-8):
        return c_tilde
    if np.isclose(gamma, 1.0, atol=1e-8):
        return np.exp(c_tilde)
    base = 1.0 + (1.0 - gamma) * c_tilde
    return np.where(base > 0.0, np.power(base, 1.0 / (1.0 - gamma)), np.nan)


def compute_series_2d(arrays: Dict[str, np.ndarray], rho: float) -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(arrays["z"], dtype=float)
    c_tilde = np.asarray(arrays["c"], dtype=float)
    xc_tilde = np.asarray(arrays["xc"], dtype=float)
    xm_tilde = np.asarray(arrays["xm"], dtype=float)
    gamma = float(arrays.get("gamma", 0.0))

    c = c_tilde_to_levels(c_tilde, gamma)
    xc = np.power(np.clip(xc_tilde, 0.0, None), 1.0 / rho)
    xm = np.power(np.clip(xm_tilde, 0.0, None), 1.0 / rho)

    y = 0.5 * z * (np.square(xc) + np.square(xm))
    tax = y - c

    y_flat = y.reshape(-1)
    tax_flat = tax.reshape(-1)
    mask = np.isfinite(y_flat) & np.isfinite(tax_flat) & (y_flat >= 0.0)
    return y_flat[mask], tax_flat[mask]


def compute_series_1d(arrays: Dict[str, np.ndarray], apply_z: bool) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(arrays["y_levels"], dtype=float).reshape(-1)
    c = np.asarray(arrays["c_levels"], dtype=float).reshape(-1)
    if apply_z:
        z = np.asarray(arrays.get("z_assigned", np.ones_like(y)), dtype=float).reshape(-1)
        if z.size == y.size:
            y = y * z
    tax = y - c
    mask = np.isfinite(y) & np.isfinite(tax) & (y >= 0.0)
    y = y[mask]
    tax = tax[mask]
    order = np.argsort(y)
    return y[order], tax[order]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replicate response Figure 1 (first subplot): tax level vs labor earnings, 2D scatter vs 1D line.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python frontend/plot/plot_response_figure1_panel1.py \\
    --solution-2d tutorials/runs/psd_n100_empirical_g0_z/solutions/solver/solver_empirical_gamma0_N100.jld2 \\
    --solution-1d tutorials/runs/pushforward1d_empirical_n100_g0_z_pk/solutions/solver/solver_1d.jld2 \\
    --output-dir figures/paper --prefix response_fig1_panel1_empirical_n100
""",
    )
    parser.add_argument("--solution-2d", required=True, type=str, help="Path to 2D solver .jld2.")
    parser.add_argument("--solution-1d", required=True, type=str, help="Path to 1D solver .jld2.")
    parser.add_argument("--rho", type=float, default=2.8, help="Rho parameter used to transform stored x to levels (default: 2.8).")
    parser.add_argument(
        "--ignore-z-in-1d",
        action="store_true",
        help="Do not multiply 1D y_levels by z_assigned (not recommended for Figure-1 replication).",
    )
    parser.add_argument(
        "--allow-z-mismatch",
        action="store_true",
        help="Allow plotting when 2D has heterogeneous z but 1D does not.",
    )
    parser.add_argument("--output-dir", type=str, default="figures/paper", help="Output directory (default: figures/paper).")
    parser.add_argument("--prefix", type=str, default="response_figure1_panel1_empirical_n100", help="Filename prefix.")
    parser.add_argument("--x-min", type=float, default=0.0, help="x-axis lower bound (default: 0.0).")
    parser.add_argument("--x-max", type=parse_optional_float, default=40.0, help="x-axis upper bound, or 'none' (default: 40).")
    parser.add_argument("--y-min", type=float, default=0.0, help="y-axis lower bound (default: 0.0).")
    parser.add_argument("--y-max", type=parse_optional_float, default=6.0, help="y-axis upper bound, or 'none' (default: 6).")
    parser.add_argument("--scatter-size", type=float, default=3.0, help="2D scatter marker size (default: 3).")
    parser.add_argument("--scatter-alpha", type=float, default=0.9, help="2D scatter alpha (default: 0.9).")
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
    parser.add_argument("--no-pdf", action="store_true", help="Do not write PDF output.")
    args = parser.parse_args()

    apply_plot_style()

    path_2d = Path(args.solution_2d)
    path_1d = Path(args.solution_1d)
    if not path_2d.is_file():
        raise FileNotFoundError(f"2D solution not found: {path_2d}")
    if not path_1d.is_file():
        raise FileNotFoundError(f"1D solution not found: {path_1d}")

    arrays_2d = load_2d_solution_arrays(
        path_2d,
        julia_cmd=args.julia_cmd,
        julia_project=args.julia_project,
    )
    arrays_1d = load_1d_solution_arrays(
        path_1d,
        julia_cmd=args.julia_cmd,
        julia_project=args.julia_project,
    )

    y2, t2 = compute_series_2d(arrays_2d, rho=float(args.rho))
    apply_z_1d = not bool(args.ignore_z_in_1d)
    y1, t1 = compute_series_1d(arrays_1d, apply_z=apply_z_1d)

    z2 = np.asarray(arrays_2d.get("z", np.ones(1)), dtype=float)
    z1 = np.asarray(arrays_1d.get("z_assigned", np.ones(1)), dtype=float)
    use_z_1d = bool(np.asarray(arrays_1d.get("use_z", np.array(False))).reshape(-1)[0])
    has_hetero_z_2d = np.nanmax(z2) - np.nanmin(z2) > 1e-8
    has_hetero_z_1d = np.nanmax(z1) - np.nanmin(z1) > 1e-8
    if has_hetero_z_2d and not (use_z_1d and has_hetero_z_1d):
        msg = (
            "Z-regime mismatch: 2D solution has heterogeneous z but 1D solution is effectively no-z. "
            "Use a 1D with-z solve (frontend/cli/run_1d_pushforward.jl with [input].use_z=true), "
            "or pass --allow-z-mismatch."
        )
        if args.allow_z_mismatch:
            print("Warning: " + msg)
        else:
            raise RuntimeError(msg)

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.scatter(
        y2,
        t2,
        s=args.scatter_size,
        color="#0b1f35",
        alpha=args.scatter_alpha,
        marker=".",
        label="2D model",
    )
    ax.plot(y1, t1, color="#e76f51", linewidth=1.8, label="1D equivalent")

    ax.set_xlabel(r"$y(\alpha)$")
    ax.set_ylabel(r"$y(\alpha)-c(\alpha)$")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", frameon=False)

    if args.x_max is None:
        ax.set_xlim(left=args.x_min)
    else:
        ax.set_xlim(args.x_min, float(args.x_max))
    if args.y_max is None:
        ax.set_ylim(bottom=args.y_min)
    else:
        ax.set_ylim(args.y_min, float(args.y_max))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{args.prefix}.png"
    pdf_path = output_dir / f"{args.prefix}.pdf"

    fig.tight_layout(pad=0.1)
    fig.savefig(png_path, dpi=args.dpi, bbox_inches="tight", pad_inches=0.0)
    if not args.no_pdf:
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)

    print(f"Saved {png_path}")
    if not args.no_pdf:
        print(f"Saved {pdf_path}")


if __name__ == "__main__":
    main()
