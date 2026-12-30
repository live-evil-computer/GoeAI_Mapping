"""Evaluator: strict GT-isolated logging, q-space primary metrics, p-space reference metrics, and GT-free web fallback."""

from __future__ import annotations

import logging
from typing import Any, Dict, Sequence, Tuple

import numpy as np

from training.losses import untilt_logits, untilt_probs
from training.metrics import (
    evaluate_probs_vs_gt,
    evaluate_probs_vs_pseudo,
    evaluate_pseudo_vs_gt,
    label_distribution,
    li_threshold,
)


def _has_valid_gt(gts: Dict[str, np.ndarray], keys: Sequence[str]) -> bool:
    for k in keys:
        gt = gts.get(k)
        if gt is not None and np.any(gt != 255):
            return True
    return False


class Evaluator:
    """Computes and formats all pseudo-label, per-round, and final evaluation metrics."""

    def __init__(self, logger: logging.Logger, eval_cfg: Dict[str, Any]) -> None:
        self.logger = logger
        self.prob_space = eval_cfg.get("prob_space", "q")
        self.final_threshold_mode = str(eval_cfg.get("final_threshold", "0.5")).lower()
        self.report_both_spaces = bool(eval_cfg.get("report_both_spaces", True))

    @staticmethod
    def calibrate_predictions(
        raw_probs: Dict[str, np.ndarray],
        class_weights: Tuple[float, float],
        raw_logits: Dict[str, np.ndarray] | None = None,
    ) -> Dict[str, np.ndarray]:
        w_r, w_n = class_weights
        if raw_logits is not None:
            return {k: untilt_logits(v, w_r, w_n) for k, v in raw_logits.items()}
        return {k: untilt_probs(v, w_r, w_n) for k, v in raw_probs.items()}

    def log_pseudo_label_status(
        self,
        round_idx: int,
        labels: Dict[str, np.ndarray],
        gts: Dict[str, np.ndarray],
        train_val_keys: Sequence[str],
        all_keys: Sequence[str],
    ) -> Dict[str, Any]:
        dist = label_distribution(labels, all_keys)
        ov = dist["overall"]
        self.logger.info(
            f"[Round {round_idx:02d} Pseudo-Label Dist] "
            f"Non-rice={ov['non_rice']*100:.2f}% | Rice={ov['rice']*100:.2f}% | Uncertain={ov['uncertain']*100:.2f}%"
        )
        vs_gt_tv: Dict[str, Any] = {}
        vs_gt_all: Dict[str, Any] = {}
        if _has_valid_gt(gts, all_keys):
            vs_gt_tv = evaluate_pseudo_vs_gt(labels, gts, train_val_keys)
            vs_gt_all = evaluate_pseudo_vs_gt(labels, gts, all_keys)
            am = vs_gt_all["after_mask"]["pooled"]
            bm = vs_gt_all["before_mask"]["pooled"]
            self.logger.info(
                f"[Round {round_idx:02d} Pseudo vs GT (All, log-only)] "
                f"after_mask F1={am['f1']*100:.2f} (P={am['precision']*100:.2f} R={am['recall']*100:.2f} OA={am['oa']*100:.2f}) | "
                f"before_mask F1={bm['f1']*100:.2f} (P={bm['precision']*100:.2f} R={bm['recall']*100:.2f})"
            )
        return {
            "distribution": dist,
            "vs_gt_train_val": vs_gt_tv,
            "vs_gt_all": vs_gt_all,
        }

    def evaluate_split_gt(
        self,
        tag: str,
        probs: Dict[str, np.ndarray],
        gts: Dict[str, np.ndarray],
        keys: Sequence[str],
        threshold: float = 0.5,
        log_regions: bool = False,
    ) -> Dict[str, Any]:
        res = evaluate_probs_vs_gt(probs, gts, keys, threshold=threshold)
        if not keys or not _has_valid_gt(gts, keys):
            return res
        p = res["pooled"]
        m = res["macro"]
        self.logger.info(
            f"[{tag} @{threshold:.4f}] pooled OA={p['oa']*100:.2f} P={p['precision']*100:.2f} "
            f"R={p['recall']*100:.2f} F1={p['f1']*100:.2f} IoU={p['iou']*100:.2f} | macro F1={m['f1']*100:.2f}"
        )
        if log_regions and res["by_region"]:
            reg_str = " | ".join(
                f"{r}: F1={vals['f1']*100:.2f} (P={vals['precision']*100:.2f} R={vals['recall']*100:.2f})"
                for r, vals in res["by_region"].items()
            )
            self.logger.info(f"[{tag} Regions] {reg_str}")
        return res

    def evaluate_split_pseudo(
        self,
        tag: str,
        probs: Dict[str, np.ndarray],
        labels: Dict[str, np.ndarray],
        keys: Sequence[str],
        threshold: float = 0.5,
    ) -> Dict[str, Any]:
        res = evaluate_probs_vs_pseudo(probs, labels, keys, threshold=threshold)
        if not keys:
            return res
        p = res["pooled"]
        self.logger.info(
            f"[{tag} @{threshold:.4f}] pseudo OA={p['oa']*100:.2f} P={p['precision']*100:.2f} "
            f"R={p['recall']*100:.2f} F1={p['f1']*100:.2f} IoU={p['iou']*100:.2f}"
        )
        return res

    def evaluate_val_epoch(
        self,
        round_idx: int,
        epoch: int,
        val_probs: Dict[str, np.ndarray],
        labels: Dict[str, np.ndarray],
        gts: Dict[str, np.ndarray],
        val_keys: Sequence[str],
        train_loss: float,
        train_acc: float,
        val_pseudo_loss: float,
    ) -> Dict[str, Any]:
        vs_pseudo = evaluate_probs_vs_pseudo(val_probs, labels, val_keys, threshold=0.5)
        vs_gt = evaluate_probs_vs_gt(val_probs, gts, val_keys, threshold=0.5)
        vp = vs_pseudo["pooled"]
        if _has_valid_gt(gts, val_keys):
            vg = vs_gt["pooled"]
            self.logger.info(
                f"[R{round_idx:02d} E{epoch:02d}] train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}% "
                f"val_ploss={val_pseudo_loss:.4f} | val_pseudo F1={vp['f1']*100:.2f} | "
                f"val_GT(log) OA={vg['oa']*100:.2f} P={vg['precision']*100:.2f} R={vg['recall']*100:.2f} "
                f"F1={vg['f1']*100:.2f} IoU={vg['iou']*100:.2f}"
            )
        else:
            self.logger.info(
                f"[R{round_idx:02d} E{epoch:02d}] train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}% "
                f"val_ploss={val_pseudo_loss:.4f} | val_pseudo OA={vp['oa']*100:.2f} "
                f"P={vp['precision']*100:.2f} R={vp['recall']*100:.2f} F1={vp['f1']*100:.2f}"
            )
        return {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "val_pseudo_loss": float(val_pseudo_loss),
            "val_vs_pseudo": vs_pseudo,
            "val_vs_gt": vs_gt,
        }

    def final_evaluate(
        self,
        raw_probs: Dict[str, np.ndarray],
        q_probs: Dict[str, np.ndarray],
        labels: Dict[str, np.ndarray],
        gts: Dict[str, np.ndarray],
        train_keys: Sequence[str],
        val_keys: Sequence[str],
        test_keys: Sequence[str],
    ) -> Dict[str, Any]:
        """Run final evaluation strictly without GT-based threshold selection."""
        primary_probs = q_probs if self.prob_space == "q" else raw_probs

        thr_keys = list(val_keys) if val_keys else (list(test_keys) if test_keys else list(train_keys))
        if self.final_threshold_mode == "li":
            thr_primary = li_threshold(primary_probs, keys=thr_keys)
        else:
            thr_primary = 0.5

        space_tag = f"{self.prob_space}-space"
        self.logger.info(
            f"=== Final Evaluation ({space_tag}, mode={self.final_threshold_mode}, thr={thr_primary:.4f}) ==="
        )

        final_train = self.evaluate_split_gt(f"Final train GT ({space_tag})", primary_probs, gts, train_keys, thr_primary)
        final_val = self.evaluate_split_gt(f"Final val GT ({space_tag})", primary_probs, gts, val_keys, thr_primary)
        final_test = self.evaluate_split_gt(
            f"Final test GT ({space_tag})", primary_probs, gts, test_keys, thr_primary, log_regions=True
        )
        final_test_05 = self.evaluate_split_gt(
            f"Final test GT ({space_tag} @0.5)", primary_probs, gts, test_keys, 0.5, log_regions=False
        )

        pseudo_eval_keys = list(val_keys) if val_keys else list(train_keys)
        final_val_pseudo = self.evaluate_split_pseudo(
            f"Final val Pseudo ({space_tag})", primary_probs, labels, pseudo_eval_keys, thr_primary
        )

        out: Dict[str, Any] = {
            "prob_space": self.prob_space,
            "final_threshold_mode": self.final_threshold_mode,
            "final_threshold": float(thr_primary),
            "has_gt": _has_valid_gt(gts, list(train_keys) + list(val_keys) + list(test_keys)),
            "final_train_gt": final_train,
            "final_val_gt": final_val,
            "final_test": final_test,
            "final_test_0.5": final_test_05,
            "final_val_pseudo": final_val_pseudo,
        }

        if self.report_both_spaces and test_keys and _has_valid_gt(gts, test_keys):
            thr_q_li = li_threshold(q_probs, keys=thr_keys)
            thr_p_li = li_threshold(raw_probs, keys=thr_keys)
            out["reference"] = {
                "q_at_0.5": self.evaluate_split_gt("Ref test GT (q-space)", q_probs, gts, test_keys, 0.5),
                "q_at_li": self.evaluate_split_gt("Ref test GT (q-space Li)", q_probs, gts, test_keys, thr_q_li),
                "p_at_0.5": self.evaluate_split_gt("Ref test GT (p-space)", raw_probs, gts, test_keys, 0.5),
                "p_at_li": self.evaluate_split_gt("Ref test GT (p-space Li)", raw_probs, gts, test_keys, thr_p_li),
            }

        return out
