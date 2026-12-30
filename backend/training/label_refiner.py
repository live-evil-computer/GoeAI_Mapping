"""PGPLR pseudo-label refinement with candidate-pool Top-k% throttling, strict pool isolation, and stability gating."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from training.dataset import key_to_region
from training.losses import untilt_logits, untilt_probs


class PGPLRRefiner:
    """Progressive Guided Pseudo-Label Refinement (PGPLR, APD-DL v2.2).

    Supports two quantile pooling strategies under `mode="paper"`:
    1. `pool_mode="candidate_topk"` (recommended):
       - Computes Q_hi strictly over upgrade candidates (label != 1, i.e., N and U pixels)
         in `pool_keys` at quantile `1 - top_k_pos`. Existing Rice (1) pixels automatically
         yield head slots, and expansion is genuinely throttled even when rice is ~12% of pixels.
       - Computes Q_lo strictly over downgrade candidates (label != 0, i.e., R and U pixels)
         in `pool_keys` at quantile `top_k_neg`. Existing Non-rice (0) pixels automatically
         yield tail slots, preventing Q_lo > Q_hi inversion.
    2. `pool_mode="global_lock"` (legacy paper mode, fixed unlock):
       - Computes Q_hi/Q_lo over all pixels in `pool_keys`, excluding `_locked_rice` from
         Q_hi and `_locked_noni` from Q_lo. Unlocks cleanly if a pixel is demoted/upgraded.

    In both modes:
    - Quantiles are computed strictly on `pool_keys` (default = train only, excluding test).
    - Single-step transitions (0->2, 2->1, 1->2, 2->0) are applied to `all_keys` (train+val+test).
    """

    def __init__(
        self,
        mode: str = "paper",
        pool_mode: str = "candidate_topk",
        tau_high: float = 0.90,
        tau_low: float = 0.10,
        q_high: float = 0.90,
        q_low: float = 0.10,
        top_k_pos: float = 0.015,
        top_k_neg: float = 0.020,
        lock_confident: bool = True,
        untilt: bool = True,
        per_region: bool = False,
        adaptive_strategy: str = "budget",
        adaptive_budget_init: float = 0.05,
        adaptive_budget_decay: float = 0.8,
        otsu_margin: float = 0.05,
        stability_max_std_pos: Optional[float] = None,
        stability_max_std_neg: Optional[float] = None,
    ) -> None:
        self.mode = mode
        self.pool_mode = pool_mode
        self.tau_high = float(tau_high)
        self.tau_low = float(tau_low)
        self.q_high = float(q_high)
        self.q_low = float(q_low)
        self.top_k_pos = float(top_k_pos)
        self.top_k_neg = float(top_k_neg)
        self.lock_confident = bool(lock_confident)
        self.untilt = bool(untilt)
        self.per_region = bool(per_region)
        self.adaptive_strategy = adaptive_strategy
        self.adaptive_budget_init = float(adaptive_budget_init)
        self.adaptive_budget_decay = float(adaptive_budget_decay)
        self.otsu_margin = float(otsu_margin)
        self.stability_max_std_pos = None if stability_max_std_pos is None else float(stability_max_std_pos)
        self.stability_max_std_neg = None if stability_max_std_neg is None else float(stability_max_std_neg)

        self._locked_rice: Dict[str, np.ndarray] = {}
        self._locked_noni: Dict[str, np.ndarray] = {}

    def _ensure_locks(self, labels: Dict[str, np.ndarray], keys: Sequence[str]) -> None:
        for k in keys:
            shape = labels[k].shape
            if k not in self._locked_rice or self._locked_rice[k].shape != shape:
                self._locked_rice[k] = np.zeros(shape, dtype=bool)
            if k not in self._locked_noni or self._locked_noni[k].shape != shape:
                self._locked_noni[k] = np.zeros(shape, dtype=bool)

    def _calibrate(
        self,
        probs: Dict[str, np.ndarray],
        keys: Sequence[str],
        class_weights: Optional[Tuple[float, float]] = None,
        logits: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, np.ndarray]:
        if not self.untilt or class_weights is None:
            return {k: np.asarray(probs[k], dtype=np.float32) for k in keys}
        w_r, w_n = class_weights
        if logits is not None:
            return {k: untilt_logits(logits[k], w_r, w_n) for k in keys}
        return {k: untilt_probs(probs[k], w_r, w_n) for k in keys}

    def _compute_pool_quantiles(
        self,
        labels: Dict[str, np.ndarray],
        q_map: Dict[str, np.ndarray],
        pool_keys: Sequence[str],
    ) -> Tuple[float, float]:
        hi_chunks: List[np.ndarray] = []
        lo_chunks: List[np.ndarray] = []

        if self.pool_mode == "candidate_topk":
            for k in pool_keys:
                q = q_map[k]
                lbl = labels[k]
                cand_hi = (lbl != 1)
                cand_lo = (lbl != 0)
                if cand_hi.any():
                    hi_chunks.append(q[cand_hi])
                if cand_lo.any():
                    lo_chunks.append(q[cand_lo])

            q_hi = float(np.quantile(np.concatenate(hi_chunks), 1.0 - self.top_k_pos)) if hi_chunks else 1.0
            q_lo = float(np.quantile(np.concatenate(lo_chunks), self.top_k_neg)) if lo_chunks else 0.0
            return q_hi, q_lo

        for k in pool_keys:
            q = q_map[k]
            if self.lock_confident:
                hi_mask = ~self._locked_rice[k]
                lo_mask = ~self._locked_noni[k]
                if hi_mask.any():
                    hi_chunks.append(q[hi_mask])
                if lo_mask.any():
                    lo_chunks.append(q[lo_mask])
            else:
                hi_chunks.append(q.ravel())
                lo_chunks.append(q.ravel())

        q_hi = float(np.quantile(np.concatenate(hi_chunks), self.q_high)) if hi_chunks else self.tau_high
        q_lo = float(np.quantile(np.concatenate(lo_chunks), self.q_low)) if lo_chunks else self.tau_low
        return q_hi, q_lo

    def update(
        self,
        labels: Dict[str, np.ndarray],
        probs: Dict[str, np.ndarray],
        all_keys: Sequence[str],
        pool_keys: Optional[Sequence[str]] = None,
        round_idx: int = 1,
        class_weights: Optional[Tuple[float, float]] = None,
        logits: Optional[Dict[str, np.ndarray]] = None,
        std_map: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Update pseudo-labels across all_keys using quantiles computed strictly on pool_keys."""
        self._ensure_locks(labels, all_keys)
        use_pool = list(pool_keys) if pool_keys is not None else list(all_keys)
        q_map = self._calibrate(probs, all_keys, class_weights=class_weights, logits=logits)

        if self.mode == "paper":
            return self._update_paper(labels, q_map, all_keys, use_pool, std_map=std_map)
        if self.mode == "threshold":
            return self._update_threshold(labels, q_map, all_keys)
        if self.mode == "legacy":
            return self._update_legacy(labels, q_map, all_keys)
        if self.mode == "adaptive":
            return self._update_adaptive(labels, q_map, all_keys, use_pool, round_idx)
        raise ValueError(f"Unsupported refiner mode: {self.mode}")

    def _update_paper(
        self,
        labels: Dict[str, np.ndarray],
        q_map: Dict[str, np.ndarray],
        all_keys: Sequence[str],
        pool_keys: Sequence[str],
        std_map: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        per_region_q: Dict[str, Dict[str, float]] = {}

        if self.per_region:
            reg_pool: Dict[str, List[str]] = {}
            for k in pool_keys:
                reg_pool.setdefault(key_to_region(k), []).append(k)
            global_hi, global_lo = self._compute_pool_quantiles(labels, q_map, pool_keys)
            for reg, rkeys in sorted(reg_pool.items()):
                r_hi, r_lo = self._compute_pool_quantiles(labels, q_map, rkeys)
                per_region_q[reg] = {"q_hi": r_hi, "q_lo": r_lo}
            q_hi_mean = float(np.mean([v["q_hi"] for v in per_region_q.values()])) if per_region_q else global_hi
            q_lo_mean = float(np.mean([v["q_lo"] for v in per_region_q.values()])) if per_region_q else global_lo
        else:
            global_hi, global_lo = self._compute_pool_quantiles(labels, q_map, pool_keys)
            q_hi_mean, q_lo_mean = global_hi, global_lo

        new_labels: Dict[str, np.ndarray] = {}
        locked_rice_pool_cnt = 0
        locked_noni_pool_cnt = 0
        stab_blocked_pos = 0
        stab_blocked_neg = 0
        stab_cand_pos = 0
        stab_cand_neg = 0
        pool_set = set(pool_keys)

        for k in all_keys:
            old = labels[k]
            q = q_map[k]
            if self.per_region:
                reg = key_to_region(k)
                q_hi = per_region_q.get(reg, {}).get("q_hi", global_hi)
                q_lo = per_region_q.get(reg, {}).get("q_lo", global_lo)
            else:
                q_hi, q_lo = global_hi, global_lo

            g_plus_raw = (q > self.tau_high) & (q > q_hi)
            g_minus_raw = (q < self.tau_low) & (q < q_lo)
            if std_map is not None:
                s = std_map[k]
                g_plus = g_plus_raw & (s <= self.stability_max_std_pos) if self.stability_max_std_pos is not None else g_plus_raw
                g_minus = g_minus_raw & (s <= self.stability_max_std_neg) if self.stability_max_std_neg is not None else g_minus_raw
                stab_blocked_pos += int(np.count_nonzero(g_plus_raw & (~g_plus) & (old != 1)))
                stab_blocked_neg += int(np.count_nonzero(g_minus_raw & (~g_minus) & (old != 0)))
                stab_cand_pos += int(np.count_nonzero(g_plus_raw & (old != 1)))
                stab_cand_neg += int(np.count_nonzero(g_minus_raw & (old != 0)))
            else:
                g_plus, g_minus = g_plus_raw, g_minus_raw

            nxt = old.copy()
            n_to_u = (old == 0) & g_plus
            u_to_r = (old == 2) & g_plus
            r_to_u = (old == 1) & g_minus
            u_to_n = (old == 2) & g_minus

            nxt[n_to_u] = 2
            nxt[u_to_r] = 1
            nxt[r_to_u] = 2
            nxt[u_to_n] = 0

            if self.pool_mode == "global_lock" and self.lock_confident:
                self._locked_rice[k] |= ((old == 1) & g_plus)
                self._locked_noni[k] |= ((old == 0) & g_minus)
                self._locked_rice[k][r_to_u] = False
                self._locked_noni[k][n_to_u] = False

                if k in pool_set:
                    locked_rice_pool_cnt += int(np.count_nonzero(self._locked_rice[k]))
                    locked_noni_pool_cnt += int(np.count_nonzero(self._locked_noni[k]))

            new_labels[k] = nxt

        info = {
            "mode": "paper",
            "pool_mode": self.pool_mode,
            "untilt": self.untilt,
            "q_hi": q_hi_mean,
            "q_lo": q_lo_mean,
            "eff_hi": max(self.tau_high, q_hi_mean),
            "eff_lo": min(self.tau_low, q_lo_mean),
            "per_region": per_region_q,
            "pool_size_patches": len(pool_keys),
            "locked_rice_pool_pixels": locked_rice_pool_cnt,
            "locked_noni_pool_pixels": locked_noni_pool_cnt,
            "stability_enabled": std_map is not None,
            "stability_blocked_pos": stab_blocked_pos,
            "stability_blocked_neg": stab_blocked_neg,
            "stability_cand_pos": stab_cand_pos,
            "stability_cand_neg": stab_cand_neg,
        }
        return new_labels, info

    def _update_threshold(
        self,
        labels: Dict[str, np.ndarray],
        q_map: Dict[str, np.ndarray],
        all_keys: Sequence[str],
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        new_labels: Dict[str, np.ndarray] = {}
        for k in all_keys:
            q = q_map[k]
            nxt = np.full_like(labels[k], 2, dtype=np.uint8)
            nxt[q > self.tau_high] = 1
            nxt[q < self.tau_low] = 0
            new_labels[k] = nxt
        return new_labels, {"mode": "threshold", "untilt": self.untilt, "q_hi": self.tau_high, "q_lo": self.tau_low}

    def _update_legacy(
        self,
        labels: Dict[str, np.ndarray],
        q_map: Dict[str, np.ndarray],
        all_keys: Sequence[str],
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        new_labels: Dict[str, np.ndarray] = {}
        for k in all_keys:
            old = labels[k]
            q = q_map[k]
            nxt = old.copy()
            q93 = float(np.quantile(q, 0.93))
            q07 = float(np.quantile(q, 0.07))
            nxt[(old == 0) & (q > max(0.85, q93))] = 2
            nxt[(old == 2) & (q > max(0.80, q93))] = 1
            nxt[(old == 1) & (q < min(0.20, q07))] = 2
            nxt[(old == 2) & (q < min(0.20, q07))] = 0
            new_labels[k] = nxt
        return new_labels, {"mode": "legacy", "untilt": self.untilt}

    def _update_adaptive(
        self,
        labels: Dict[str, np.ndarray],
        q_map: Dict[str, np.ndarray],
        all_keys: Sequence[str],
        pool_keys: Sequence[str],
        round_idx: int,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        pool_vals = np.concatenate([q_map[k].ravel() for k in pool_keys])
        if self.adaptive_strategy == "otsu":
            hist, edges = np.histogram(pool_vals, bins=256, range=(0.0, 1.0))
            centers = 0.5 * (edges[:-1] + edges[1:])
            w0 = np.cumsum(hist).astype(np.float64)
            w1 = w0[-1] - w0
            m0 = np.cumsum(hist * centers) / np.maximum(w0, 1e-12)
            m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1e-12)
            var_b = w0 * w1 * (m0 - m1) ** 2
            thr = float(centers[int(np.argmax(var_b))])
            q_hi = min(0.99, thr + self.otsu_margin)
            q_lo = max(0.01, thr - self.otsu_margin)
        else:
            budget = self.adaptive_budget_init * (self.adaptive_budget_decay ** max(round_idx - 1, 0))
            q_hi = float(np.quantile(pool_vals, max(0.5, 1.0 - budget)))
            q_lo = float(np.quantile(pool_vals, min(0.5, budget)))

        new_labels: Dict[str, np.ndarray] = {}
        for k in all_keys:
            old = labels[k]
            q = q_map[k]
            g_plus = (q > self.tau_high) & (q > q_hi)
            g_minus = (q < self.tau_low) & (q < q_lo)
            nxt = old.copy()
            nxt[(old == 0) & g_plus] = 2
            nxt[(old == 2) & g_plus] = 1
            nxt[(old == 1) & g_minus] = 2
            nxt[(old == 2) & g_minus] = 0
            new_labels[k] = nxt

        return new_labels, {"mode": "adaptive", "untilt": self.untilt, "q_hi": q_hi, "q_lo": q_lo}

    def export_state(self) -> Dict[str, Dict[str, np.ndarray]]:
        """Export lock masks as pure NumPy uint8 dicts (safe for np.savez_compressed)."""
        return {
            "locked_rice": {k: v.astype(np.uint8) for k, v in self._locked_rice.items()},
            "locked_noni": {k: v.astype(np.uint8) for k, v in self._locked_noni.items()},
        }

    def import_state(self, state: Dict[str, Dict[str, np.ndarray]]) -> None:
        self._locked_rice = {k: v.astype(bool) for k, v in state.get("locked_rice", {}).items()}
        self._locked_noni = {k: v.astype(bool) for k, v in state.get("locked_noni", {}).items()}


def diff_stats(
    old_labels: Dict[str, np.ndarray],
    new_labels: Dict[str, np.ndarray],
    q_probs: Dict[str, np.ndarray],
    keys: Sequence[str],
) -> Dict[str, float]:
    """Compute pixel change ratio and non-uncertain prediction consistency in q-space."""
    changed = 0
    total = 0
    agree = 0
    valid_non_u = 0

    for k in keys:
        o = old_labels[k]
        n = new_labels[k]
        q = q_probs[k]
        changed += int(np.count_nonzero(o != n))
        total += int(o.size)

        non_u = (n != 2)
        cnt = int(np.count_nonzero(non_u))
        if cnt > 0:
            pred_bin = (q[non_u] > 0.5)
            lbl_bin = (n[non_u] == 1)
            agree += int(np.count_nonzero(pred_bin == lbl_bin))
            valid_non_u += cnt

    return {
        "change_ratio": float(changed / total) if total > 0 else 0.0,
        "changed_pixels": int(changed),
        "total_pixels": int(total),
        "consistency": float(agree / valid_non_u) if valid_non_u > 0 else 0.0,
    }


# Backward-compatible alias
LabelRefiner = PGPLRRefiner
