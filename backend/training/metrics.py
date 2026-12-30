"""Vectorized binary segmentation metrics and unsupervised Li minimum cross-entropy threshold."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np

from training.dataset import key_to_region


@dataclass
class ConfusionMatrix:
    tp: int = 0
    tn: int = 0
    fp: int = 0
    fn: int = 0

    def update(self, pred_bin: np.ndarray, gt_bin: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> None:
        if valid_mask is not None:
            p = pred_bin[valid_mask]
            g = gt_bin[valid_mask]
        else:
            p = pred_bin
            g = gt_bin
        self.tp += int(np.count_nonzero(p & g))
        self.tn += int(np.count_nonzero((~p) & (~g)))
        self.fp += int(np.count_nonzero(p & (~g)))
        self.fn += int(np.count_nonzero((~p) & g))

    def add(self, other: "ConfusionMatrix") -> None:
        self.tp += other.tp
        self.tn += other.tn
        self.fp += other.fp
        self.fn += other.fn

    def to_metrics(self) -> Dict[str, float]:
        tp, tn, fp, fn = float(self.tp), float(self.tn), float(self.fp), float(self.fn)
        total = tp + tn + fp + fn
        oa = (tp + tn) / total if total > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        return {
            "oa": oa,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": iou,
            "tp": int(self.tp),
            "tn": int(self.tn),
            "fp": int(self.fp),
            "fn": int(self.fn),
        }


def macro_average(by_region: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    keys = ("oa", "precision", "recall", "f1", "iou")
    if not by_region:
        return {k: 0.0 for k in keys}
    return {
        k: float(np.mean([m[k] for m in by_region.values()]))
        for k in keys
    }


def evaluate_probs_vs_gt(
    probs: Dict[str, np.ndarray],
    gts: Dict[str, np.ndarray],
    keys: Sequence[str],
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Evaluate binary predictions (prob > threshold) against GT (excluding gt == 255)."""
    pooled = ConfusionMatrix()
    region_cms: Dict[str, ConfusionMatrix] = {}

    for k in keys:
        gt = gts[k]
        valid = (gt != 255)
        if not valid.any():
            continue
        pred_bin = probs[k] > threshold
        gt_bin = (gt == 1)

        cm = ConfusionMatrix()
        cm.update(pred_bin, gt_bin, valid)
        pooled.add(cm)

        reg = key_to_region(k)
        if reg not in region_cms:
            region_cms[reg] = ConfusionMatrix()
        region_cms[reg].add(cm)

    by_region = {r: cm.to_metrics() for r, cm in sorted(region_cms.items())}
    return {
        "threshold": float(threshold),
        "pooled": pooled.to_metrics(),
        "by_region": by_region,
        "macro": macro_average(by_region),
    }


def evaluate_probs_vs_pseudo(
    probs: Dict[str, np.ndarray],
    labels: Dict[str, np.ndarray],
    keys: Sequence[str],
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Evaluate binary predictions against pseudo-labels (ignoring label == 2)."""
    pooled = ConfusionMatrix()
    region_cms: Dict[str, ConfusionMatrix] = {}

    for k in keys:
        lbl = labels[k]
        valid = (lbl != 2)
        if not valid.any():
            continue
        pred_bin = probs[k] > threshold
        lbl_bin = (lbl == 1)

        cm = ConfusionMatrix()
        cm.update(pred_bin, lbl_bin, valid)
        pooled.add(cm)

        reg = key_to_region(k)
        if reg not in region_cms:
            region_cms[reg] = ConfusionMatrix()
        region_cms[reg].add(cm)

    by_region = {r: cm.to_metrics() for r, cm in sorted(region_cms.items())}
    return {
        "threshold": float(threshold),
        "pooled": pooled.to_metrics(),
        "by_region": by_region,
        "macro": macro_average(by_region),
    }


def evaluate_pseudo_vs_gt(
    labels: Dict[str, np.ndarray],
    gts: Dict[str, np.ndarray],
    keys: Sequence[str],
) -> Dict[str, object]:
    """Evaluate pseudo-labels vs GT with both after_mask (ignore label==2) and before_mask (label==2 as 0)."""
    cm_after = ConfusionMatrix()
    cm_before = ConfusionMatrix()
    reg_after: Dict[str, ConfusionMatrix] = {}
    reg_before: Dict[str, ConfusionMatrix] = {}

    for k in keys:
        lbl = labels[k]
        gt = gts[k]
        valid_gt = (gt != 255)
        if not valid_gt.any():
            continue
        gt_bin = (gt == 1)
        pred_rice = (lbl == 1)
        valid_after = valid_gt & (lbl != 2)

        reg = key_to_region(k)
        reg_after.setdefault(reg, ConfusionMatrix())
        reg_before.setdefault(reg, ConfusionMatrix())

        if valid_after.any():
            cm_a = ConfusionMatrix()
            cm_a.update(pred_rice, gt_bin, valid_after)
            cm_after.add(cm_a)
            reg_after[reg].add(cm_a)

        cm_b = ConfusionMatrix()
        cm_b.update(pred_rice, gt_bin, valid_gt)
        cm_before.add(cm_b)
        reg_before[reg].add(cm_b)

    by_reg_after = {r: cm.to_metrics() for r, cm in sorted(reg_after.items())}
    by_reg_before = {r: cm.to_metrics() for r, cm in sorted(reg_before.items())}
    return {
        "after_mask": {
            "pooled": cm_after.to_metrics(),
            "by_region": by_reg_after,
            "macro": macro_average(by_reg_after),
        },
        "before_mask": {
            "pooled": cm_before.to_metrics(),
            "by_region": by_reg_before,
            "macro": macro_average(by_reg_before),
        },
    }


def label_distribution(labels: Dict[str, np.ndarray], keys: Sequence[str]) -> Dict[str, object]:
    """Compute 0/1/2 class ratios overall and per region."""
    total = np.zeros(3, dtype=np.int64)
    by_reg: Dict[str, np.ndarray] = {}
    for k in keys:
        lbl = labels[k]
        c0 = int(np.count_nonzero(lbl == 0))
        c1 = int(np.count_nonzero(lbl == 1))
        c2 = int(np.count_nonzero(lbl == 2))
        counts = np.array([c0, c1, c2], dtype=np.int64)
        total += counts
        reg = key_to_region(k)
        by_reg[reg] = by_reg.get(reg, np.zeros(3, dtype=np.int64)) + counts

    def _to_ratio(c: np.ndarray) -> Dict[str, float]:
        s = float(c.sum())
        if s == 0:
            return {"non_rice": 0.0, "rice": 0.0, "uncertain": 0.0}
        return {
            "non_rice": float(c[0] / s),
            "rice": float(c[1] / s),
            "uncertain": float(c[2] / s),
        }

    return {
        "overall": _to_ratio(total),
        "by_region": {r: _to_ratio(c) for r, c in sorted(by_reg.items())},
        "counts": {"class_0": int(total[0]), "class_1": int(total[1]), "class_2": int(total[2]), "total": int(total.sum())},
    }


def li_threshold(
    probs: Dict[str, np.ndarray] | np.ndarray,
    keys: Optional[Sequence[str]] = None,
    tol: float = 1e-6,
    max_iter: int = 100,
    eps: float = 1e-12,
) -> float:
    """Unsupervised Li & Lee minimum cross-entropy thresholding on probability values.

    Uses exact iterative update: t <- (mu1 - mu0) / (ln(mu1) - ln(mu0)) in float64.
    Strictly unsupervised: never uses GT.
    """
    if isinstance(probs, dict):
        use_keys = list(keys) if keys is not None else list(probs.keys())
        arrays = [np.asarray(probs[k], dtype=np.float64).ravel() for k in use_keys]
    else:
        arrays = [np.asarray(probs, dtype=np.float64).ravel()]

    if not arrays:
        return 0.5

    total_sum = sum(float(a.sum()) for a in arrays)
    total_cnt = sum(int(a.size) for a in arrays)
    if total_cnt == 0:
        return 0.5
    t = total_sum / total_cnt
    t = min(max(t, eps), 1.0 - eps)

    for _ in range(max_iter):
        sum0 = 0.0
        cnt0 = 0
        sum1 = 0.0
        cnt1 = 0
        for a in arrays:
            m1 = a > t
            c1 = int(np.count_nonzero(m1))
            c0 = a.size - c1
            if c1 > 0:
                sum1 += float(a[m1].sum())
                cnt1 += c1
            if c0 > 0:
                sum0 += float(a[~m1].sum())
                cnt0 += c0

        if cnt0 == 0 or cnt1 == 0:
            break

        mu0 = max(sum0 / cnt0, eps)
        mu1 = max(sum1 / cnt1, eps)
        if abs(mu1 - mu0) < eps:
            break

        t_new = (mu1 - mu0) / (math.log(mu1) - math.log(mu0))
        if not math.isfinite(t_new):
            break
        if abs(t_new - t) < tol:
            t = t_new
            break
        t = t_new

    return float(min(max(t, 0.0), 1.0))
