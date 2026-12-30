"""TriMask-RVW prior pseudo-label generator (APD-DL v2.2 paper section 3.1.1 / Fig. 4).

Implements the transplanting-period physical prior rules:
1. CIE chromaticity (SWIR, NIR, Red -> R, G, B -> x, y) with cubic lower bound y_lower(x).
2. Tightened 5% boundary -> Region A (high-confidence rice candidates, y > 1.05 * y_lower).
3. Relaxed 10% boundary minus Region A -> Region B (semantic uncertain buffer, y > 0.90 * y_lower).
4. Cross-validation with physiological (NDVI in (0.05, 0.40)) and hydrological (NDWI in (-0.30, -0.10)) constraints:
   - Default (`allow_region_b_upgrade=True`, matches flowchart):
       Region A & both constraints -> Rice (1)
       Region A & ~both constraints -> Uncertain (2) (downgraded)
       Region B & both constraints -> Rice (1) (upgraded)
       Region B & ~both constraints -> Uncertain (2) (kept)
       Outside Region A U Region B -> Non-rice (0)
   - Optional `allow_region_b_upgrade=False`:
       Keeps Region B strictly Uncertain (2) even if NDVI/NDWI are satisfied.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


LABEL_NON_RICE = 0
LABEL_RICE = 1
LABEL_UNCERTAIN = 2

TRIMASK_DEFAULTS = {
    "tighten_factor": 1.05,
    "relax_factor": 0.90,
    "x_range": (0.235, 0.346),
    "y_max": 0.50,
    "ndvi_range": (0.05, 0.40),
    "ndwi_range": (-0.30, -0.10),
    "allow_region_b_upgrade": True,
}


def compute_cie_chromaticity(
    red: np.ndarray,
    nir: np.ndarray,
    swir: np.ndarray,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map (SWIR, NIR, Red) as (R, G, B) to CIE chromaticity (x, y) and validity mask."""
    r = swir.astype(np.float64, copy=False)
    g = nir.astype(np.float64, copy=False)
    b = red.astype(np.float64, copy=False)

    X = 2.7689 * r + 1.7517 * g + 1.1302 * b
    Y = 1.0000 * r + 4.5907 * g + 0.0601 * b
    Z = 0.0565 * g + 5.5943 * b

    denom = X + Y + Z
    valid = np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z) & (denom > eps)

    x = np.zeros_like(denom, dtype=np.float64)
    y = np.zeros_like(denom, dtype=np.float64)
    x[valid] = X[valid] / denom[valid]
    y[valid] = Y[valid] / denom[valid]
    return x, y, valid


def y_lower_curve(x: np.ndarray) -> np.ndarray:
    """Baseline cubic lower boundary y_lower(x) in CIE chromaticity space."""
    return 282.82119 * (x ** 3) - 227.05549 * (x ** 2) + 60.62184 * x - 5.03751


def generate_trimask_rvw(
    red: np.ndarray,
    green: np.ndarray,
    nir: np.ndarray,
    swir: np.ndarray,
    tighten_factor: float = 1.05,
    relax_factor: float = 0.90,
    x_range: Tuple[float, float] = (0.235, 0.346),
    y_max: float = 0.50,
    ndvi_range: Tuple[float, float] = (0.05, 0.40),
    ndwi_range: Tuple[float, float] = (-0.30, -0.10),
    allow_region_b_upgrade: bool = True,
    return_diagnostics: bool = False,
) -> np.ndarray | Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Generate uint8 TriMask-RVW pseudo-labels (0=Non-rice, 1=Rice, 2=Uncertain)."""
    x, y, valid_cie = compute_cie_chromaticity(red, nir, swir)
    y_low = y_lower_curve(x)

    in_box = valid_cie & (x > x_range[0]) & (x < x_range[1]) & (y < y_max)
    region_a = in_box & (y > tighten_factor * y_low)
    region_b_buffer = in_box & (y > relax_factor * y_low) & (~region_a)

    r64 = red.astype(np.float64, copy=False)
    g64 = green.astype(np.float64, copy=False)
    n64 = nir.astype(np.float64, copy=False)

    ndvi_den = n64 + r64
    ndwi_den = g64 + n64
    valid_idx = (
        np.isfinite(r64)
        & np.isfinite(g64)
        & np.isfinite(n64)
        & (np.abs(ndvi_den) > 1e-12)
        & (np.abs(ndwi_den) > 1e-12)
    )

    ndvi = np.zeros_like(r64, dtype=np.float64)
    ndwi = np.zeros_like(r64, dtype=np.float64)
    ndvi[valid_idx] = (n64[valid_idx] - r64[valid_idx]) / ndvi_den[valid_idx]
    ndwi[valid_idx] = (g64[valid_idx] - n64[valid_idx]) / ndwi_den[valid_idx]

    ndvi_ok = valid_idx & (ndvi > ndvi_range[0]) & (ndvi < ndvi_range[1])
    ndwi_ok = valid_idx & (ndwi > ndwi_range[0]) & (ndwi < ndwi_range[1])
    both_ok = ndvi_ok & ndwi_ok

    label = np.full(red.shape, LABEL_NON_RICE, dtype=np.uint8)

    label[region_a & both_ok] = LABEL_RICE
    label[region_a & (~both_ok)] = LABEL_UNCERTAIN

    if allow_region_b_upgrade:
        label[region_b_buffer & both_ok] = LABEL_RICE
        label[region_b_buffer & (~both_ok)] = LABEL_UNCERTAIN
    else:
        label[region_b_buffer] = LABEL_UNCERTAIN

    if return_diagnostics:
        return label, {
            "x": x,
            "y": y,
            "y_lower": y_low,
            "region_a": region_a,
            "region_b_buffer": region_b_buffer,
            "ndvi": ndvi,
            "ndwi": ndwi,
            "both_constraints": both_ok,
        }
    return label


def generate_trimask_from_stack(
    img_chw: np.ndarray,
    band_indices: Dict[str, int] | None = None,
    **kwargs,
) -> np.ndarray:
    """Convenience wrapper for 5-band (B2, B3, B4, B8, B11) CHW array."""
    idx = band_indices or {"green": 1, "red": 2, "nir": 3, "swir": 4}
    return generate_trimask_rvw(
        red=img_chw[idx["red"]],
        green=img_chw[idx["green"]],
        nir=img_chw[idx["nir"]],
        swir=img_chw[idx["swir"]],
        **kwargs,
    )
