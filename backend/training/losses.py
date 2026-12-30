"""Class-weighted BCE loss and mathematically stable logit/prob untilt calibration (APD-DL v2.2)."""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import numpy as np


def compute_class_weights(
    labels: Dict[str, np.ndarray],
    train_keys: Sequence[str],
    mode: str = "paper",
) -> Tuple[float, float]:
    """Compute (w_R, w_N) strictly from current round's train pseudo-labels (ignoring label==2).

    Modes:
        paper:
            w_R = sqrt(M_N) / (sqrt(M_N) + sqrt(M_R))
            w_N = sqrt(M_R) / (sqrt(M_N) + sqrt(M_R))
        unweighted:
            (0.5, 0.5)
        legacy:
            (1.0, 0.3)
    """
    if mode == "unweighted":
        return 0.5, 0.5
    if mode == "legacy":
        return 1.0, 0.3

    m_r = 0
    m_n = 0
    for k in train_keys:
        lbl = labels[k]
        m_r += int(np.count_nonzero(lbl == 1))
        m_n += int(np.count_nonzero(lbl == 0))

    if m_r == 0 or m_n == 0:
        return 0.5, 0.5

    sr = math.sqrt(float(m_r))
    sn = math.sqrt(float(m_n))
    denom = sr + sn
    return float(sn / denom), float(sr / denom)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x64 = np.clip(np.asarray(x, dtype=np.float64), -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-x64))).astype(np.float32)


def untilt_logits(logits: np.ndarray, w_r: float, w_n: float) -> np.ndarray:
    """Convert raw logits z from weighted BCE to calibrated posterior q = sigmoid(z - log(w_R / w_N)).

    Numerically exact and avoids 0/0 saturation near p=0 or p=1.
    """
    shift = math.log(max(w_r, 1e-12) / max(w_n, 1e-12))
    z = np.asarray(logits, dtype=np.float64) - shift
    return _sigmoid_np(z)


def untilt_probs(probs: np.ndarray, w_r: float, w_n: float, eps: float = 1e-12) -> np.ndarray:
    """Invert weighted-BCE tilt in probability space: q = p*w_N / (p*w_N + (1-p)*w_R)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    num = p * float(w_n)
    den = np.maximum(num + (1.0 - p) * float(w_r), eps)
    return (num / den).astype(np.float32)


def weighted_bce_torch(
    logits,
    targets,
    w_r: float,
    w_n: float,
):
    """PyTorch class-weighted BCE ignoring uncertain pixels (label == 2).

    Always computes loss in float32 for numerical safety under AMP fp16.
    Supports logits of shape (B, 1, H, W), (B, H, W), or legacy (B, 2, H, W) [channel 1].
    """
    import torch
    import torch.nn.functional as F

    if logits.ndim == 4:
        if logits.shape[1] == 1:
            z = logits[:, 0]
        elif logits.shape[1] == 2:
            z = logits[:, 1]
        else:
            raise ValueError(f"Expected 1 or 2 output channels, got {logits.shape[1]}")
    elif logits.ndim == 3:
        z = logits
    else:
        raise ValueError(f"Unexpected logits shape: {tuple(logits.shape)}")

    z_f32 = z.float()
    valid = (targets != 2)
    y_f32 = (targets == 1).float()

    bce = F.binary_cross_entropy_with_logits(z_f32, y_f32, reduction="none")
    pixel_w = torch.where(targets == 1, float(w_r), float(w_n))
    weighted = bce * pixel_w * valid.float()

    denom = valid.float().sum().clamp_min(1.0)
    return weighted.sum() / denom
