#!/usr/bin/env python3
"""
Shared TOML config loader for price grid generation.

Config schema:

[paths]
data_file = "data/acs_individual_5pct_tau030_eta11.dta"
output = "data/price_grid_with_z_N100.npz"
cache_dir = "data/cache/price_grid"
z_file = ""  # optional; defaults to data_file when z.enabled = true

[price]
grid_size = 100
bandwidth = 0.03            # float or [bw_cognitive, bw_manual]
lower_quantile = 0.05
upper_quantile = 1.0
rho = 2.8

[runtime]
use_resampling = false
max_samples = 100000
force_recompute = false
verbose = true

[z]
enabled = true
grid_size = 10000
bandwidth = 0.01
lower_quantile = 0.01
upper_quantile = 0.99
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple, Union

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore


Bandwidth = Union[float, Tuple[float, float]]


def _resolve_path(path_value: str, root_dir: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (root_dir / path).resolve()


def _parse_bandwidth(value: Any, field_name: str) -> Bandwidth:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, list):
        if len(value) == 1:
            return float(value[0])
        if len(value) == 2:
            return (float(value[0]), float(value[1]))
    raise ValueError(
        f"{field_name} must be a float (isotropic) or two-element list (anisotropic)."
    )


def load_price_grid_config(config_path: Union[str, Path], root_dir: Union[str, Path]) -> Dict[str, Any]:
    """
    Load a TOML config and return kwargs for generate_price_grid(...).
    """
    root = Path(root_dir).resolve()
    cfg_path = Path(config_path)
    if not cfg_path.is_absolute():
        cfg_path = (root / cfg_path).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")

    with cfg_path.open("rb") as f:
        cfg = tomllib.load(f)

    paths_cfg = dict(cfg.get("paths", {}))
    price_cfg = dict(cfg.get("price", {}))
    runtime_cfg = dict(cfg.get("runtime", {}))
    z_cfg = dict(cfg.get("z", {}))

    data_file = _resolve_path(
        str(paths_cfg.get("data_file", "data/acs_individual_5pct_tau030_eta11.dta")),
        root,
    )

    grid_size = int(price_cfg.get("grid_size", 50))
    z_enabled = bool(z_cfg.get("enabled", False))
    default_output = (
        f"data/price_grid_with_z_N{grid_size}.npz"
        if z_enabled
        else f"data/price_grid_N{grid_size}.npz"
    )
    output_file = _resolve_path(str(paths_cfg.get("output", default_output)), root)
    cache_dir = _resolve_path(str(paths_cfg.get("cache_dir", "data/cache/price_grid")), root)

    z_file_raw = str(paths_cfg.get("z_file", "")).strip()
    if z_enabled:
        if z_file_raw:
            z_file = _resolve_path(z_file_raw, root)
        else:
            z_file = data_file
        z_file_str = str(z_file)
    else:
        z_file_str = None

    kwargs = {
        "data_file": str(data_file),
        "output_file": str(output_file),
        "bandwidth": _parse_bandwidth(price_cfg.get("bandwidth", 0.03), "price.bandwidth"),
        "grid_size": grid_size,
        "lower_quantile": float(price_cfg.get("lower_quantile", 0.05)),
        "upper_quantile": float(price_cfg.get("upper_quantile", 1.0)),
        "rho": float(price_cfg.get("rho", 2.8)),
        "use_resampling": bool(runtime_cfg.get("use_resampling", False)),
        "max_samples": int(runtime_cfg.get("max_samples", 100000)),
        "cache_dir": str(cache_dir),
        "force_recompute": bool(runtime_cfg.get("force_recompute", False)),
        "z_file": z_file_str,
        "z_grid_size": int(z_cfg.get("grid_size", 10000)),
        "z_bandwidth": float(z_cfg.get("bandwidth", 0.01)),
        "z_lower_quantile": float(z_cfg.get("lower_quantile", 0.01)),
        "z_upper_quantile": float(z_cfg.get("upper_quantile", 0.99)),
        "verbose": bool(runtime_cfg.get("verbose", True)),
    }
    kwargs["config_path"] = str(cfg_path)
    return kwargs
