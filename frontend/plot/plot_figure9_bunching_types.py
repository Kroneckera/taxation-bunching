#!/usr/bin/env python3
"""
Generate Figure-9-style blunt and targeted bunching plots.

This script writes two files per run:
1. Allocation space: (x_c, x_m)
2. Type space:       (alpha_c, alpha_m)

Color mapping:
- Orange: unbunched
- Blue:   targeted bunching
- Green:  blunt bunching

Bunching detection:
- Hessian/Jacobian bunching proxy (same family as Figure 7):
  log10(|det J| + 1e-12) < hessian_threshold (default: -6.0).

By default, blunt cutoffs are auto-detected via an elbow fit on the lower envelope
of bunched allocations. You can override either cutoff from CLI.

Usage examples:
  python frontend/plot/plot_figure9_bunching_types.py \
    --solution-file tutorials/runs/psd_n200_empirical_g0_z/solutions/solver/solver_empirical_gamma0_N200.jld2 \
    --output-dir figures/paper/N200 --prefix figure9_empirical_n200_g0

  python frontend/plot/plot_figure9_bunching_types.py --batch-n200

  python frontend/plot/plot_figure9_bunching_types.py \
    --solution-file tutorials/runs/psd_n200_empirical_g1_z/solutions/solver/solver_empirical_gamma1_N200.jld2 \
    --cutoff-mode manual --xc-low-cut 0.30 --xm-low-cut 0.30
"""

from __future__ import annotations

import argparse
import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


UNBUNCHED = 0
TARGETED = 1
BLUNT = 2

COLOR_UNBUNCHED = "#E58606"
COLOR_TARGETED = "#1F4E79"
COLOR_BLUNT = "#0A8F08"


@dataclass(frozen=True)
class RunSpec:
    name: str
    solution_file: Path
    default_prefix: str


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
            "axes.titlesize": 18,
            "axes.labelsize": 17,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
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
    with tempfile.TemporaryDirectory(prefix="fig9_solution_") as tmpdir:
        tmp_npz = Path(tmpdir) / "solution_arrays.npz"
        julia_code = f"""
using JLD2, NPZ
path = "{_julia_literal(solution_path.resolve())}"
obj = load(path)["single_stored_object"]
f = getfield(obj, 1)
p  = Array{{Float64,3}}(f[1])
xc = Array{{Float64,2}}(f[8])
xm = Array{{Float64,2}}(f[9])
gamma = Float64(f[18])
NPZ.npzwrite("{_julia_literal(tmp_npz)}", Dict(
    "p" => p, "xc" => xc, "xm" => xm, "gamma" => gamma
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


def to_task_levels(x_tilde: np.ndarray, rho: float) -> np.ndarray:
    return np.power(np.clip(np.asarray(x_tilde, dtype=float), 0.0, None), 1.0 / rho)


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or values.size < 3:
        return values
    w = int(window)
    if w % 2 == 0:
        w += 1
    if values.size < w:
        return values
    pad = w // 2
    kernel = np.ones(w, dtype=float) / float(w)
    padded = np.pad(values, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def lower_envelope(x: np.ndarray, y: np.ndarray, bins: int) -> Tuple[np.ndarray, np.ndarray]:
    if x.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    x_min = float(np.min(x))
    x_max = float(np.max(x))
    if not np.isfinite(x_min) or not np.isfinite(x_max) or x_max <= x_min:
        return np.array([], dtype=float), np.array([], dtype=float)

    edges = np.linspace(x_min, x_max, bins + 1)
    centers: list[float] = []
    mins: list[float] = []

    for b in range(bins):
        lo = edges[b]
        hi = edges[b + 1]
        if b < bins - 1:
            mask = (x >= lo) & (x < hi)
        else:
            mask = (x >= lo) & (x <= hi)
        if not np.any(mask):
            continue
        centers.append(float(np.mean(x[mask])))
        mins.append(float(np.min(y[mask])))

    if not centers:
        return np.array([], dtype=float), np.array([], dtype=float)

    xc = np.asarray(centers, dtype=float)
    ym = np.asarray(mins, dtype=float)
    order = np.argsort(xc)
    return xc[order], ym[order]


def piecewise_elbow_index(x: np.ndarray, y: np.ndarray, min_support: int) -> int | None:
    n = int(x.size)
    ms = max(int(min_support), 2)
    if n < 2 * ms + 1:
        return None

    best_idx = None
    best_sse = float("inf")

    for k in range(ms, n - ms):
        x_left = x[: k + 1]
        y_left = y[: k + 1]
        x_right = x[k:]
        y_right = y[k:]

        p_left = np.polyfit(x_left, y_left, 1)
        p_right = np.polyfit(x_right, y_right, 1)
        left_hat = np.polyval(p_left, x_left)
        right_hat = np.polyval(p_right, x_right)

        sse = float(np.sum((y_left - left_hat) ** 2) + np.sum((y_right - right_hat) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_idx = k

    return best_idx


def auto_detect_cutoffs(
    x_c_bunched: np.ndarray,
    x_m_bunched: np.ndarray,
    smooth_window: int,
    min_support: int,
) -> Tuple[float, float, Dict[str, float | str]]:
    n = int(x_c_bunched.size)
    if n == 0:
        return 0.0, 0.0, {"method": "empty", "support": 0}

    if n < 25:
        xc_q = float(np.quantile(x_c_bunched, 0.30))
        xm_q = float(np.quantile(x_m_bunched, 0.30))
        return xc_q, xm_q, {"method": "quantile_fallback", "support": n}

    bins = int(np.clip(round(math.sqrt(n)), 20, 160))

    env_xc, env_xm = lower_envelope(x_c_bunched, x_m_bunched, bins)
    env_xm2, env_xc2 = lower_envelope(x_m_bunched, x_c_bunched, bins)

    if env_xc.size == 0 or env_xm2.size == 0:
        xc_q = float(np.quantile(x_c_bunched, 0.30))
        xm_q = float(np.quantile(x_m_bunched, 0.30))
        return xc_q, xm_q, {"method": "quantile_fallback", "support": n}

    env_xm_s = moving_average(env_xm, smooth_window)
    env_xc2_s = moving_average(env_xc2, smooth_window)

    k1 = piecewise_elbow_index(env_xc, env_xm_s, min_support)
    k2 = piecewise_elbow_index(env_xm2, env_xc2_s, min_support)

    xc_candidates: list[float] = []
    xm_candidates: list[float] = []

    if k1 is not None:
        xc_candidates.append(float(env_xc[k1]))
        xm_candidates.append(float(env_xm_s[k1]))

    if k2 is not None:
        xc_candidates.append(float(env_xc2_s[k2]))
        xm_candidates.append(float(env_xm2[k2]))

    if not xc_candidates or not xm_candidates:
        xc_q = float(np.quantile(x_c_bunched, 0.30))
        xm_q = float(np.quantile(x_m_bunched, 0.30))
        return xc_q, xm_q, {"method": "quantile_fallback", "support": n}

    xc_cut = float(np.median(np.asarray(xc_candidates, dtype=float)))
    xm_cut = float(np.median(np.asarray(xm_candidates, dtype=float)))

    xc_cut = float(np.clip(xc_cut, float(np.min(x_c_bunched)), float(np.max(x_c_bunched))))
    xm_cut = float(np.clip(xm_cut, float(np.min(x_m_bunched)), float(np.max(x_m_bunched))))

    return xc_cut, xm_cut, {
        "method": "elbow",
        "support": n,
        "bins": bins,
        "k1": -1 if k1 is None else int(k1),
        "k2": -1 if k2 is None else int(k2),
    }


def diff_operator(arr: np.ndarray, axis: int) -> np.ndarray:
    """
    Match src/utilities.jl finite-difference operator:
    forward at low boundary, backward at high boundary, centered inside.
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


def detect_bunched_types_hessian(
    xc_tilde: np.ndarray,
    xm_tilde: np.ndarray,
    pc: np.ndarray,
    pm: np.ndarray,
    hessian_threshold: float,
) -> Tuple[np.ndarray, np.ndarray]:
    if xc_tilde.shape != xm_tilde.shape:
        raise ValueError("xc and xm arrays must have same shape.")
    if xc_tilde.shape[0] < 3 or xc_tilde.shape[1] < 3:
        raise ValueError("Need at least 3x3 grid for derivative-based bunching detection.")
    if pc.size != xc_tilde.shape[0] or pm.size != xc_tilde.shape[1]:
        raise ValueError("pc/pm sizes must match xc/xm grid dimensions.")

    dpc = float(np.mean(np.diff(pc)))
    dpm = float(np.mean(np.diff(pm)))
    dpc = abs(dpc)
    dpm = abs(dpm)
    if dpc <= 0.0 or dpm <= 0.0:
        raise ValueError("Non-positive grid spacing detected for p-grid.")

    d_xc_dpc = diff_operator(xc_tilde, axis=0) / dpc
    d_xc_dpm = diff_operator(xc_tilde, axis=1) / dpm
    d_xm_dpc = diff_operator(xm_tilde, axis=0) / dpc
    d_xm_dpm = diff_operator(xm_tilde, axis=1) / dpm
    det_j = d_xc_dpc * d_xm_dpm - d_xc_dpm * d_xm_dpc
    logdet = np.log10(np.abs(det_j) + 1e-12)

    bunch = logdet < float(hessian_threshold)
    bunch[0, :] = False
    bunch[-1, :] = False
    bunch[:, 0] = False
    bunch[:, -1] = False
    bunch[~np.isfinite(logdet)] = False
    return bunch, logdet


def classify_points(
    bunched_mask: np.ndarray,
    x_c: np.ndarray,
    x_m: np.ndarray,
    xc_cut: float,
    xm_cut: float,
) -> np.ndarray:
    labels = np.full(bunched_mask.shape, UNBUNCHED, dtype=np.int8)
    blunt = bunched_mask & (x_c <= xc_cut) & (x_m <= xm_cut)
    targeted = bunched_mask & ~blunt
    labels[targeted] = TARGETED
    labels[blunt] = BLUNT
    return labels


def connected_components_8(mask: np.ndarray) -> Tuple[np.ndarray, list[np.ndarray]]:
    """
    8-neighbor connected components on a boolean mask.
    Returns:
      comp_id: int array with -1 for non-mask cells
      components: list of arrays with shape (k, 2), each row is (i, j)
    """
    if mask.ndim != 2:
        raise ValueError("connected_components_8 expects a 2D mask.")

    n0, n1 = mask.shape
    comp_id = np.full((n0, n1), -1, dtype=np.int32)
    components: list[np.ndarray] = []
    cid = 0

    for i in range(n0):
        for j in range(n1):
            if (not mask[i, j]) or comp_id[i, j] >= 0:
                continue

            stack = [(i, j)]
            comp_id[i, j] = cid
            pixels: list[tuple[int, int]] = []

            while stack:
                r, c = stack.pop()
                pixels.append((r, c))
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        rr = r + dr
                        cc = c + dc
                        if rr < 0 or rr >= n0 or cc < 0 or cc >= n1:
                            continue
                        if mask[rr, cc] and comp_id[rr, cc] < 0:
                            comp_id[rr, cc] = cid
                            stack.append((rr, cc))

            components.append(np.asarray(pixels, dtype=np.int32))
            cid += 1

    return comp_id, components


def classify_points_gamma0_components(
    bunched_mask: np.ndarray,
    x_c: np.ndarray,
    x_m: np.ndarray,
    xc_cut_fallback: float,
    xm_cut_fallback: float,
    merged_quantile: float = 0.35,
) -> Tuple[np.ndarray, Dict[str, float | int | str]]:
    """
    Gamma=0 classifier:
    - Use connected components in bunched type-space (8-neighbor).
    - Blunt = low-low component touching both lower boundaries.
    - Targeted = other bunching components.
    Fallbacks:
    - If no component touches both low boundaries: cutoff-based split.
    - If exactly one component exists and it is low-low: split that component
      by corner-distance quantile.
    """
    labels = np.full(bunched_mask.shape, UNBUNCHED, dtype=np.int8)
    comp_id, components = connected_components_8(bunched_mask)
    n_components = len(components)

    if n_components == 0:
        return labels, {
            "mode": "component_gamma0_empty",
            "n_components": 0,
            "blunt_component_size": 0,
            "targeted_component_size": 0,
        }

    active_rows, active_cols = np.where(bunched_mask)
    global_i_min = int(np.min(active_rows))
    global_j_min = int(np.min(active_cols))

    comp_stats = []
    for idx, pts in enumerate(components):
        i_min = int(np.min(pts[:, 0]))
        j_min = int(np.min(pts[:, 1]))
        size = int(pts.shape[0])
        # Use lowest active bunched indices (not literal 0), because boundary
        # rows/cols are intentionally removed in Hessian detection.
        touches_low_c = (i_min <= global_i_min)
        touches_low_m = (j_min <= global_j_min)
        comp_stats.append((idx, i_min, j_min, size, touches_low_c, touches_low_m))

    both_low = [s for s in comp_stats if s[4] and s[5]]

    # Fallback: no low-low component found.
    if len(both_low) == 0:
        labels = classify_points(
            bunched_mask=bunched_mask,
            x_c=x_c,
            x_m=x_m,
            xc_cut=xc_cut_fallback,
            xm_cut=xm_cut_fallback,
        )
        return labels, {
            "mode": "fallback_cutoff_no_lowlow",
            "n_components": int(n_components),
            "blunt_component_size": int(np.count_nonzero(labels == BLUNT)),
            "targeted_component_size": int(np.count_nonzero(labels == TARGETED)),
        }

    # Prefer the component closest to low-low corner; tie-break by larger size.
    both_low = sorted(both_low, key=lambda t: (t[1] + t[2], -t[3]))
    blunt_comp = int(both_low[0][0])

    # Fallback: merged single component. Split by corner-distance quantile.
    if n_components == 1:
        pts = components[0]
        n0, n1 = bunched_mask.shape
        denom_i = max(n0 - 1, 1)
        denom_j = max(n1 - 1, 1)
        di = pts[:, 0].astype(float) / float(denom_i)
        dj = pts[:, 1].astype(float) / float(denom_j)
        d = np.sqrt(di * di + dj * dj)
        d_cut = float(np.quantile(d, merged_quantile))

        sel_blunt = d <= d_cut
        blunt_pts = pts[sel_blunt]
        targ_pts = pts[~sel_blunt]

        labels[blunt_pts[:, 0], blunt_pts[:, 1]] = BLUNT
        labels[targ_pts[:, 0], targ_pts[:, 1]] = TARGETED
        return labels, {
            "mode": "fallback_merged_quantile",
            "n_components": int(n_components),
            "blunt_component_size": int(blunt_pts.shape[0]),
            "targeted_component_size": int(targ_pts.shape[0]),
            "merged_quantile": float(merged_quantile),
        }

    # Main path: low-low component is blunt, all other bunching components targeted.
    labels[bunched_mask] = TARGETED
    labels[comp_id == blunt_comp] = BLUNT

    blunt_size = int(np.count_nonzero(comp_id == blunt_comp))
    targeted_size = int(np.count_nonzero(bunched_mask)) - blunt_size
    return labels, {
        "mode": "component_gamma0",
        "n_components": int(n_components),
        "blunt_component_size": int(blunt_size),
        "targeted_component_size": int(targeted_size),
        "blunt_component_id": int(blunt_comp),
    }


def resolve_alpha_bounds(
    alpha_c: np.ndarray,
    alpha_m: np.ndarray,
    amin: float | None,
    amax: float | None,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    ac_min_data = float(np.min(alpha_c))
    ac_max_data = float(np.max(alpha_c))
    am_min_data = float(np.min(alpha_m))
    am_max_data = float(np.max(alpha_m))

    ac_lo = ac_min_data if amin is None else float(amin)
    am_lo = am_min_data if amin is None else float(amin)
    ac_hi = ac_max_data if amax is None else float(amax)
    am_hi = am_max_data if amax is None else float(amax)

    ac_lo = max(ac_lo, ac_min_data)
    am_lo = max(am_lo, am_min_data)
    ac_hi = min(ac_hi, ac_max_data)
    am_hi = min(am_hi, am_max_data)

    if ac_hi <= ac_lo:
        raise ValueError(f"Invalid cognitive alpha bounds after clipping: [{ac_lo}, {ac_hi}]")
    if am_hi <= am_lo:
        raise ValueError(f"Invalid manual alpha bounds after clipping: [{am_lo}, {am_hi}]")

    return (ac_lo, ac_hi), (am_lo, am_hi)


def _scatter_by_label(ax: plt.Axes, x: np.ndarray, y: np.ndarray, labels: np.ndarray, size: float) -> None:
    specs = [
        (UNBUNCHED, COLOR_UNBUNCHED),
        (TARGETED, COLOR_TARGETED),
        (BLUNT, COLOR_BLUNT),
    ]
    for lab, color in specs:
        mask = labels == lab
        if np.any(mask):
            ax.scatter(
                x[mask],
                y[mask],
                s=size,
                c=color,
                marker="o",
                edgecolors="none",
                rasterized=True,
            )


def plot_allocation_space(
    x_c_flat: np.ndarray,
    x_m_flat: np.ndarray,
    labels_flat: np.ndarray,
    out_prefix: Path,
    dpi: int,
    no_pdf: bool,
) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    _scatter_by_label(ax, x_c_flat, x_m_flat, labels_flat, size=9.0)

    ax.set_xlabel(r"Cognitive $x_c$")
    ax.set_ylabel(r"Manual $x_m$")
    ax.set_xlim(float(np.min(x_c_flat)), float(np.max(x_c_flat)))
    ax.set_ylim(float(np.min(x_m_flat)), float(np.max(x_m_flat)))
    ax.grid(False)

    fig.tight_layout(pad=0.1)
    png_path = out_prefix.with_name(f"{out_prefix.name}_allocation_space").with_suffix(".png")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.0)
    print(f"Saved: {png_path}")
    if not no_pdf:
        pdf_path = out_prefix.with_name(f"{out_prefix.name}_allocation_space").with_suffix(".pdf")
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.0)
        print(f"Saved: {pdf_path}")
    plt.close(fig)


def plot_type_space(
    alpha_c_flat: np.ndarray,
    alpha_m_flat: np.ndarray,
    labels_flat: np.ndarray,
    out_prefix: Path,
    dpi: int,
    no_pdf: bool,
) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    _scatter_by_label(ax, alpha_c_flat, alpha_m_flat, labels_flat, size=8.0)

    ax.set_xlabel(r"Cognitive $\alpha_c$")
    ax.set_ylabel(r"Manual $\alpha_m$")
    ax.set_xlim(float(np.min(alpha_c_flat)), float(np.max(alpha_c_flat)))
    ax.set_ylim(float(np.min(alpha_m_flat)), float(np.max(alpha_m_flat)))
    ax.grid(False)

    fig.tight_layout(pad=0.1)
    png_path = out_prefix.with_name(f"{out_prefix.name}_type_space").with_suffix(".png")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.0)
    print(f"Saved: {png_path}")
    if not no_pdf:
        pdf_path = out_prefix.with_name(f"{out_prefix.name}_type_space").with_suffix(".pdf")
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.0)
        print(f"Saved: {pdf_path}")
    plt.close(fig)


def n200_default_runs() -> list[RunSpec]:
    return [
        RunSpec(
            name="psd_n200_empirical_g0_z",
            solution_file=Path("tutorials/runs/psd_n200_empirical_g0_z/solutions/solver/solver_empirical_gamma0_N200.jld2"),
            default_prefix="figure9_empirical_n200_g0",
        ),
        RunSpec(
            name="psd_n200_empirical_g1_z",
            solution_file=Path("tutorials/runs/psd_n200_empirical_g1_z/solutions/solver/solver_empirical_gamma1_N200.jld2"),
            default_prefix="figure9_empirical_n200_g1_z",
        ),
        RunSpec(
            name="psd_n200_empirical_g1_noz",
            solution_file=Path("tutorials/runs/psd_n200_empirical_g1_noz/solutions/solver/solver_empirical_gamma1_N200.jld2"),
            default_prefix="figure9_empirical_n200_g1_noz",
        ),
    ]


def resolve_cutoffs(
    cutoff_mode: str,
    x_c_bunched: np.ndarray,
    x_m_bunched: np.ndarray,
    xc_low_cut: float | None,
    xm_low_cut: float | None,
    smooth_window: int,
    min_support: int,
) -> Tuple[float, float, Dict[str, float | str]]:
    if cutoff_mode == "manual":
        if xc_low_cut is None or xm_low_cut is None:
            raise ValueError("Manual cutoff mode requires both --xc-low-cut and --xm-low-cut")
        return float(xc_low_cut), float(xm_low_cut), {"method": "manual", "support": int(x_c_bunched.size)}

    xc_auto, xm_auto, meta = auto_detect_cutoffs(
        x_c_bunched=x_c_bunched,
        x_m_bunched=x_m_bunched,
        smooth_window=smooth_window,
        min_support=min_support,
    )

    if xc_low_cut is not None:
        xc_auto = float(xc_low_cut)
        meta["xc_override"] = 1.0
    if xm_low_cut is not None:
        xm_auto = float(xm_low_cut)
        meta["xm_override"] = 1.0

    return float(xc_auto), float(xm_auto), meta


def run_single(
    solution_file: Path,
    output_dir: Path,
    prefix: str,
    rho: float,
    hessian_threshold: float | None,
    cutoff_mode: str,
    xc_low_cut: float | None,
    xm_low_cut: float | None,
    xc_threshold: float | None,
    xm_threshold: float | None,
    amin: float | None,
    amax: float | None,
    elbow_smooth_window: int,
    elbow_min_support: int,
    dpi: int,
    no_pdf: bool,
    julia_cmd: str,
    julia_project: str,
) -> None:
    if not solution_file.exists():
        raise FileNotFoundError(f"Solution file not found: {solution_file}")

    arrays = load_solution_arrays(
        solution_file,
        julia_cmd=julia_cmd,
        julia_project=julia_project,
    )
    gamma = float(np.asarray(arrays["gamma"]).item())
    hessian_thr_eff = float(hessian_threshold) if hessian_threshold is not None else (-5.8 if np.isclose(gamma, 0.0, atol=1e-8) else -6.0)
    alpha_c, alpha_m, order_c, order_m = build_alpha_axes(np.asarray(arrays["p"], dtype=float), rho)

    xc_tilde = np.asarray(arrays["xc"], dtype=float)[order_c, :][:, order_m]
    xm_tilde = np.asarray(arrays["xm"], dtype=float)[order_c, :][:, order_m]
    pc = np.asarray(arrays["p"][0, :, 0], dtype=float)[order_c]
    pm = np.asarray(arrays["p"][1, 0, :], dtype=float)[order_m]

    bunched_mask, logdet = detect_bunched_types_hessian(
        xc_tilde=xc_tilde,
        xm_tilde=xm_tilde,
        pc=pc,
        pm=pm,
        hessian_threshold=hessian_thr_eff,
    )

    x_c = to_task_levels(xc_tilde, rho)
    x_m = to_task_levels(xm_tilde, rho)

    x_c_bunched = x_c[bunched_mask]
    x_m_bunched = x_m[bunched_mask]

    xc_cut, xm_cut, cutoff_meta = resolve_cutoffs(
        cutoff_mode=cutoff_mode,
        x_c_bunched=x_c_bunched,
        x_m_bunched=x_m_bunched,
        xc_low_cut=xc_low_cut,
        xm_low_cut=xm_low_cut,
        smooth_window=elbow_smooth_window,
        min_support=elbow_min_support,
    )

    # Classification mode:
    # gamma=0 -> component geometry in type space
    # gamma!=0 -> keep existing cutoff split
    if np.isclose(gamma, 0.0, atol=1e-8):
        labels, class_meta = classify_points_gamma0_components(
            bunched_mask=bunched_mask,
            x_c=x_c,
            x_m=x_m,
            xc_cut_fallback=xc_cut,
            xm_cut_fallback=xm_cut,
            merged_quantile=0.35,
        )
    else:
        labels = classify_points(
            bunched_mask=bunched_mask,
            x_c=x_c,
            x_m=x_m,
            xc_cut=xc_cut,
            xm_cut=xm_cut,
        )
        _, comps_tmp = connected_components_8(bunched_mask)
        class_meta = {
            "mode": "cutoff_gamma1",
            "n_components": int(len(comps_tmp)),
            "blunt_component_size": int(np.count_nonzero(labels == BLUNT)),
            "targeted_component_size": int(np.count_nonzero(labels == TARGETED)),
        }

    ac_grid, am_grid = np.meshgrid(alpha_c, alpha_m, indexing="ij")
    ac_bounds, am_bounds = resolve_alpha_bounds(
        alpha_c=alpha_c,
        alpha_m=alpha_m,
        amin=amin,
        amax=amax,
    )
    alpha_window = (
        (ac_grid >= ac_bounds[0])
        & (ac_grid <= ac_bounds[1])
        & (am_grid >= am_bounds[0])
        & (am_grid <= am_bounds[1])
    )
    if int(np.count_nonzero(alpha_window)) == 0:
        raise ValueError(
            "Alpha range filter removed all points. "
            f"Resolved bounds: ac={ac_bounds}, am={am_bounds}"
        )

    # Allocation-space-only thresholds.
    # If thresholds are not provided and gamma == 0, default to 2.2.
    xc_thr_eff = float(xc_threshold) if xc_threshold is not None else (2.2 if np.isclose(gamma, 0.0, atol=1e-8) else None)
    xm_thr_eff = float(xm_threshold) if xm_threshold is not None else (2.2 if np.isclose(gamma, 0.0, atol=1e-8) else None)

    alloc_window = alpha_window.copy()
    if xc_thr_eff is not None:
        alloc_window &= x_c <= xc_thr_eff
    if xm_thr_eff is not None:
        alloc_window &= x_m <= xm_thr_eff

    if int(np.count_nonzero(alloc_window)) == 0:
        raise ValueError(
            "Allocation threshold filter removed all points. "
            f"xc_threshold={xc_thr_eff}, xm_threshold={xm_thr_eff}"
        )

    labels_flat = labels[alpha_window]

    out_prefix = output_dir / prefix
    plot_allocation_space(
        x_c_flat=x_c[alloc_window],
        x_m_flat=x_m[alloc_window],
        labels_flat=labels[alloc_window],
        out_prefix=out_prefix,
        dpi=dpi,
        no_pdf=no_pdf,
    )
    plot_type_space(
        alpha_c_flat=ac_grid[alpha_window],
        alpha_m_flat=am_grid[alpha_window],
        labels_flat=labels_flat,
        out_prefix=out_prefix,
        dpi=dpi,
        no_pdf=no_pdf,
    )

    bunched_share = float(np.mean(bunched_mask))
    blunt_share = float(np.mean(labels == BLUNT))
    targeted_share = float(np.mean(labels == TARGETED))

    print(
        "Run summary:",
        f"prefix={prefix}",
        f"hessian_threshold={hessian_thr_eff:g}",
        f"logdet_min={float(np.nanmin(logdet)):.6f}",
        f"logdet_max={float(np.nanmax(logdet)):.6f}",
        f"bunched_share={bunched_share:.6f}",
        f"blunt_share={blunt_share:.6f}",
        f"targeted_share={targeted_share:.6f}",
        f"plotted_points={int(np.count_nonzero(alpha_window))}",
        f"allocation_points={int(np.count_nonzero(alloc_window))}",
        f"ac_bounds=({ac_bounds[0]:.6f},{ac_bounds[1]:.6f})",
        f"am_bounds=({am_bounds[0]:.6f},{am_bounds[1]:.6f})",
        f"gamma={gamma:.6f}",
        f"classification_mode={class_meta.get('mode', 'unknown')}",
        f"n_components={int(class_meta.get('n_components', -1))}",
        f"blunt_component_size={int(class_meta.get('blunt_component_size', -1))}",
        f"targeted_component_size={int(class_meta.get('targeted_component_size', -1))}",
        f"xc_threshold={xc_thr_eff}",
        f"xm_threshold={xm_thr_eff}",
        f"xc_cut={xc_cut:.6f}",
        f"xm_cut={xm_cut:.6f}",
        f"cutoff_method={cutoff_meta.get('method', 'unknown')}",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Figure-9-style blunt/targeted bunching plots (allocation + type space).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--solution-file", type=str, default=None, help="Path to solver .jld2 file (single-run mode).")
    parser.add_argument("--batch-n200", action="store_true", help="Generate all N=200 empirical runs (g0_z, g1_z, g1_noz).")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory. Defaults: figures/paper (single) or figures/paper/N200 (batch).")
    parser.add_argument("--prefix", type=str, default=None, help="Output prefix for single-run mode.")
    parser.add_argument("--rho", type=float, default=2.8, help="CES rho used for level transform and alpha mapping (default: 2.8).")
    parser.add_argument(
        "--hessian-threshold",
        type=parse_optional_float,
        default=None,
        help="Bunching threshold on log10(|det J|+1e-12). Defaults: -5.8 for gamma=0, -6.0 otherwise.",
    )
    parser.add_argument(
        "--amin",
        type=parse_optional_float,
        default=None,
        help="Lower alpha bound for both alpha_c and alpha_m. Use 'none' for data-driven minimum.",
    )
    parser.add_argument(
        "--amax",
        type=parse_optional_float,
        default=1.0,
        help="Upper alpha bound for both alpha_c and alpha_m (default: 1.0). Use 'none' for data maximum.",
    )
    parser.add_argument("--cutoff-mode", choices=["auto", "manual"], default="auto", help="Blunt cutoff mode (default: auto).")
    parser.add_argument("--xc-low-cut", type=float, default=None, help="Override cutoff for cognitive tasks x_c.")
    parser.add_argument("--xm-low-cut", type=float, default=None, help="Override cutoff for manual tasks x_m.")
    parser.add_argument(
        "--xc-threshold",
        type=parse_optional_float,
        default=None,
        help="Allocation-space-only upper threshold for x_c. If omitted and gamma=0, defaults to 2.2.",
    )
    parser.add_argument(
        "--xm-threshold",
        type=parse_optional_float,
        default=None,
        help="Allocation-space-only upper threshold for x_m. If omitted and gamma=0, defaults to 2.2.",
    )
    parser.add_argument("--auto-cutoff-method", choices=["elbow"], default="elbow", help="Auto cutoff method (default: elbow).")
    parser.add_argument("--elbow-smooth-window", type=int, default=5, help="Moving-average window for envelope smoothing (default: 5).")
    parser.add_argument("--elbow-min-support", type=int, default=6, help="Min support points per elbow segment (default: 6).")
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
    parser.add_argument("--no-show", action="store_true", help="Accepted for CLI parity; plots are saved only.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.xc_threshold is not None and float(args.xc_threshold) <= 0.0:
        print("Error: --xc-threshold must be positive when provided")
        return 1
    if args.xm_threshold is not None and float(args.xm_threshold) <= 0.0:
        print("Error: --xm-threshold must be positive when provided")
        return 1
    if args.amax is not None and args.amin is not None and float(args.amax) <= float(args.amin):
        print("Error: --amax must be greater than --amin")
        return 1

    if args.batch_n200 and args.solution_file is not None:
        print("Error: use either --batch-n200 or --solution-file, not both")
        return 1

    if not args.batch_n200 and args.solution_file is None:
        print("Error: provide --solution-file or use --batch-n200")
        return 1

    if args.auto_cutoff_method != "elbow":
        print("Error: only --auto-cutoff-method elbow is supported")
        return 1

    apply_plot_style()

    runs: list[RunSpec]
    if args.batch_n200:
        runs = n200_default_runs()
        output_dir = Path(args.output_dir) if args.output_dir else Path("figures/paper/N200")
    else:
        solution = Path(str(args.solution_file))
        default_prefix = solution.stem.replace("solver_", "figure9_")
        prefix = str(args.prefix) if args.prefix else default_prefix
        runs = [RunSpec(name=prefix, solution_file=solution, default_prefix=prefix)]
        output_dir = Path(args.output_dir) if args.output_dir else Path("figures/paper")

    output_dir.mkdir(parents=True, exist_ok=True)

    for run in runs:
        prefix = run.default_prefix
        print(f"Processing: {run.name}")
        run_single(
            solution_file=run.solution_file,
            output_dir=output_dir,
            prefix=prefix,
            rho=float(args.rho),
            hessian_threshold=None if args.hessian_threshold is None else float(args.hessian_threshold),
            cutoff_mode=str(args.cutoff_mode),
            xc_low_cut=None if args.xc_low_cut is None else float(args.xc_low_cut),
            xm_low_cut=None if args.xm_low_cut is None else float(args.xm_low_cut),
            xc_threshold=None if args.xc_threshold is None else float(args.xc_threshold),
            xm_threshold=None if args.xm_threshold is None else float(args.xm_threshold),
            amin=None if args.amin is None else float(args.amin),
            amax=None if args.amax is None else float(args.amax),
            elbow_smooth_window=int(args.elbow_smooth_window),
            elbow_min_support=int(args.elbow_min_support),
            dpi=int(args.dpi),
            no_pdf=bool(args.no_pdf),
            julia_cmd=args.julia_cmd,
            julia_project=args.julia_project,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
