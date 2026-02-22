#!/usr/bin/env python3
"""
Simple helper to inspect price-grid boundaries.
Replicates the data-prep core used by price grid generation:
- weighted quantile clamping on ability data
- CES transform p = κ * a^{-ρ}
- alpha bounds implied by p ranges
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def weighted_clamp(values: np.ndarray, weights: np.ndarray, lower_q: float, upper_q: float) -> tuple[np.ndarray, tuple[float, float]]:
    """Clip values to weighted quantile bounds and return clipped values and bounds."""
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cum = np.cumsum(w_sorted)
    total = cum[-1]

    lo = v_sorted[np.searchsorted(cum, total * lower_q)]
    hi = v_sorted[min(np.searchsorted(cum, total * upper_q), len(v_sorted) - 1)]

    return np.clip(values, lo, hi), (float(lo), float(hi))


def detect_columns(df: pd.DataFrame) -> tuple[str, str]:
    if 'a_cognitive' in df.columns:
        return 'a_cognitive', 'a_manual'
    if 'a_abstract' in df.columns:
        return 'a_abstract', 'a_routine'
    raise ValueError("Could not find ability columns: expected a_cognitive/a_manual or a_abstract/a_routine")


def main() -> None:
    parser = argparse.ArgumentParser(description='Inspect price-grid boundaries and column maxima')
    parser.add_argument('--data-file', default='data/acs_individual_5pct_tau030_eta11.dta')
    parser.add_argument('--rho', type=float, default=2.8)
    parser.add_argument('--lower-quantile', type=float, default=0.05)
    parser.add_argument('--upper-quantile', type=float, default=0.95)
    parser.add_argument('--max-cols', nargs='+', default=['perwt', 'incwage', 'cog', 'man', 'x_cognitive', 'x_manual', 'a_cognitive', 'a_manual', 'z_firm'],
                        help='Columns to print maxima for')
    parser.add_argument('--n-rows', type=int, default=5)
    args = parser.parse_args()

    data_file = Path(args.data_file)
    if not data_file.exists():
        raise FileNotFoundError(f"Data file not found: {data_file}")

    df = pd.read_stata(data_file)
    col_c, col_m = detect_columns(df)
    print(f"Loaded file: {data_file}")

    cols_needed = [col_c, col_m, 'perwt']
    miss = [c for c in cols_needed if c not in df.columns]
    if miss:
        raise ValueError(f"Missing required columns: {miss}")

    df = df.dropna(subset=cols_needed)
    a_c = df[col_c].to_numpy()
    a_m = df[col_m].to_numpy()
    w = df['perwt'].to_numpy()

    print(f"Samples after dropna: {len(df):,}")
    print(f"Columns used: {col_c}, {col_m}, perwt")
    print(f"Quantile clamp: [{args.lower_quantile}, {args.upper_quantile}]\n")

    print("Maxima per selected column:")
    for c in args.max_cols:
        if c in df.columns:
            print(f"  {c}: {df[c].max():.6f}")
        else:
            print(f"  {c}: (missing)")

    a_c_cl, (a_c_lo, a_c_hi) = weighted_clamp(a_c, w, args.lower_quantile, args.upper_quantile)
    a_m_cl, (a_m_lo, a_m_hi) = weighted_clamp(a_m, w, args.lower_quantile, args.upper_quantile)

    print("\nAbility bounds (after weighted clamping):")
    print(f"  {col_c}: [{a_c_lo:.6f}, {a_c_hi:.6f}]")
    print(f"  {col_m}: [{a_m_lo:.6f}, {a_m_hi:.6f}]")

    kappa = 1.0 / (2.0 * args.rho)
    p_c = kappa * (a_c_cl ** (-args.rho))
    p_m = kappa * (a_m_cl ** (-args.rho))

    pc_min, pc_max = float(p_c.min()), float(p_c.max())
    pm_min, pm_max = float(p_m.min()), float(p_m.max())
    alpha_c_min = (kappa / pc_max) ** (1.0 / args.rho)
    alpha_c_max = (kappa / pc_min) ** (1.0 / args.rho)
    alpha_m_min = (kappa / pm_max) ** (1.0 / args.rho)
    alpha_m_max = (kappa / pm_min) ** (1.0 / args.rho)

    print("\nPrice bounds:")
    print(f"  p_cognitive min/max: [{pc_min:.6f}, {pc_max:.6f}]")
    print(f"  p_manual min/max: [{pm_min:.6f}, {pm_max:.6f}]")
    print(f"  p_cognitive max value: {pc_max:.6f}")
    print(f"  p_manual max value: {pm_max:.6f}")

    print("\nAlpha bounds:")
    print(f"  alpha_cognitive min/max: [{alpha_c_min:.6f}, {alpha_c_max:.6f}]")
    print(f"  alpha_manual min/max: [{alpha_m_min:.6f}, {alpha_m_max:.6f}]")

    print(f"\nPrice maxima and min (sanity):")
    print(f"  p_cognitive: min={pc_min:.6f}, max={pc_max:.6f}")
    print(f"  p_manual: min={pm_min:.6f}, max={pm_max:.6f}")

    if args.n_rows > 0:
        print(f"\nHead of required columns (n={args.n_rows}):")
        show_cols = [c for c in ['perwt', col_c, col_m] if c in df.columns]
        print(df[show_cols].head(args.n_rows).to_string(index=True))


if __name__ == '__main__':
    main()
