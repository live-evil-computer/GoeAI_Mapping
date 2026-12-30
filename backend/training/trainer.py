"""APD-DL v2.2 Closed-Loop Self-Training Engine (TemporalAccumulator, RoundTrainer, IterativeEngine) for SE-V1."""

from __future__ import annotations

import gc
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from training import __version__
from training.checkpoint import CheckpointManager
from training.config import load_config, make_run_dir
from training.dataset import PatchStore, make_split, save_split
from training.evaluator import Evaluator
from training.label_refiner import PGPLRRefiner, diff_stats
from training.losses import compute_class_weights
from training.utils import close_logger, load_json, resolve_device, save_json, set_seed, setup_logger, sync_directory


class TrainingCancelledError(RuntimeError):
    """Raised when a user cancels an active training task via TaskManager."""


class TemporalAccumulator:
    """Memory-efficient online Welford mean/std accumulator for last-K epoch predictions."""

    def __init__(self) -> None:
        self.count = 0
        self.sum_logits: Dict[str, np.ndarray] = {}
        self.sum_raw: Dict[str, np.ndarray] = {}
        self.q_mean: Dict[str, np.ndarray] = {}
        self.q_m2: Dict[str, np.ndarray] = {}

    def update(
        self,
        logits: Dict[str, np.ndarray],
        raw_probs: Dict[str, np.ndarray],
        q_probs: Dict[str, np.ndarray],
    ) -> None:
        self.count += 1
        n = float(self.count)
        for k in q_probs:
            z = np.asarray(logits[k], dtype=np.float32)
            pr = np.asarray(raw_probs[k], dtype=np.float32)
            q = np.asarray(q_probs[k], dtype=np.float32)
            if self.count == 1:
                self.sum_logits[k] = z.copy()
                self.sum_raw[k] = pr.copy()
                self.q_mean[k] = q.copy()
                self.q_m2[k] = np.zeros_like(q, dtype=np.float32)
            else:
                self.sum_logits[k] += z
                self.sum_raw[k] += pr
                delta = q - self.q_mean[k]
                self.q_mean[k] += delta / n
                delta2 = q - self.q_mean[k]
                self.q_m2[k] += delta * delta2

    def finalize(self) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        if self.count == 0:
            return {}, {}, {}, {}
        n = float(self.count)
        mean_logits = {k: (v / n).astype(np.float32) for k, v in self.sum_logits.items()}
        mean_raw = {k: (v / n).astype(np.float32) for k, v in self.sum_raw.items()}
        mean_q = {k: v.astype(np.float32) for k, v in self.q_mean.items()}
        if self.count > 1:
            std_q = {k: np.sqrt(np.maximum(v / (n - 1.0), 0.0)).astype(np.float32) for k, v in self.q_m2.items()}
        else:
            std_q = {k: np.zeros_like(v, dtype=np.float32) for k, v in self.q_mean.items()}
        return mean_logits, mean_raw, mean_q, std_q


class RoundTrainer:
    """Handles per-round epoch loop, callbacks, epoch checkpointing, and optional GT-free early stopping."""

    def __init__(
        self,
        store: PatchStore,
        evaluator: Evaluator,
        ckpt_mgr: CheckpointManager,
        train_cfg: Dict[str, Any],
        logger: logging.Logger,
    ) -> None:
        self.store = store
        self.evaluator = evaluator
        self.ckpt_mgr = ckpt_mgr
        self.train_cfg = train_cfg
        self.logger = logger

    def train_round(
        self,
        model: Any,
        round_idx: int,
        total_rounds: int,
        num_epochs: int,
        train_keys: Sequence[str],
        val_keys: Sequence[str],
        labels: Dict[str, np.ndarray],
        gts: Dict[str, np.ndarray],
        class_weights: Tuple[float, float],
        is_final_round: bool = False,
        resume_epoch_ckpt: Optional[Dict[str, Any]] = None,
        all_keys: Optional[Sequence[str]] = None,
        stability_last_k: int = 0,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Tuple[List[Dict[str, Any]], Optional[TemporalAccumulator]]:
        eval_every = int(
            self.train_cfg.get("final_eval_every_n_epochs", 4)
            if is_final_round
            else self.train_cfg.get("eval_every_n_epochs", 1)
        )
        save_best_epoch = bool(self.train_cfg.get("save_best_epoch", False))
        if save_best_epoch:
            self.logger.warning(
                "[ORACLE / USES_GT] train.save_best_epoch=True selects checkpoints using val GT F1. "
                "Disable for strictly GT-free experiments!"
            )

        es_cfg = self.train_cfg.get("round_early_stop", {})
        es_enabled = bool(es_cfg.get("enabled", False))
        es_patience = int(es_cfg.get("patience", 3))
        es_min_delta = float(es_cfg.get("min_delta", 1e-4))

        best_val_gt_f1 = -1.0
        best_val_ploss = float("inf")
        no_improve = 0
        epoch_records: List[Dict[str, Any]] = []
        acc: Optional[TemporalAccumulator] = (
            TemporalAccumulator() if (stability_last_k > 0 and all_keys is not None) else None
        )
        snap_start = max(1, num_epochs - stability_last_k + 1) if acc is not None else num_epochs + 1
        eval_val_keys = list(val_keys) if val_keys else list(train_keys)

        def on_epoch_end(
            epoch: int,
            train_loss: float,
            train_acc: float,
            optimizer: Any,
            scaler: Any,
            scheduler: Any = None,
        ) -> bool:
            nonlocal best_val_gt_f1, best_val_ploss, no_improve

            if cancel_check is not None and cancel_check():
                raise TrainingCancelledError("训练任务已由用户取消")

            if acc is not None and all_keys is not None and epoch >= snap_start:
                s_logits, s_raw = model.predict_logits_and_proba(
                    self.store, all_keys, batch_size=int(self.train_cfg["batch_size"])
                )
                s_q = self.evaluator.calibrate_predictions(s_raw, class_weights, s_logits)
                acc.update(s_logits, s_raw, s_q)

            if self.train_cfg.get("save_epoch_checkpoint", True) and optimizer is not None:
                self.ckpt_mgr.save_epoch_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    round_idx=round_idx,
                    epoch=epoch,
                    class_weights=class_weights,
                    scheduler=scheduler,
                )

            should_eval = (epoch % max(eval_every, 1) == 0) or (epoch == num_epochs) or es_enabled or save_best_epoch
            if not should_eval:
                self.logger.info(
                    f"[R{round_idx:02d} E{epoch:02d}] train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}%"
                )
                epoch_records.append(
                    {"epoch": epoch, "train_loss": float(train_loss), "train_acc": float(train_acc)}
                )
                if progress_callback is not None:
                    step_cur = (round_idx - 1) * num_epochs + epoch
                    step_tot = max(total_rounds * num_epochs, step_cur)
                    progress_callback(
                        step_cur,
                        step_tot,
                        f"Round {round_idx}/{total_rounds} · Epoch {epoch}/{num_epochs} | Loss={train_loss:.4f}",
                    )
                return False

            val_logits, val_probs, val_ploss = model.predict_with_loss(
                store=self.store,
                keys=eval_val_keys,
                labels=labels,
                class_weights=class_weights,
                batch_size=int(self.train_cfg["batch_size"]),
            )
            val_eval_probs = (
                self.evaluator.calibrate_predictions(val_probs, class_weights, val_logits)
                if self.evaluator.prob_space == "q"
                else val_probs
            )
            rec = self.evaluator.evaluate_val_epoch(
                round_idx=round_idx,
                epoch=epoch,
                val_probs=val_eval_probs,
                labels=labels,
                gts=gts,
                val_keys=eval_val_keys,
                train_loss=train_loss,
                train_acc=train_acc,
                val_pseudo_loss=val_ploss,
            )
            epoch_records.append(rec)

            if progress_callback is not None:
                vp_f1 = rec["val_vs_pseudo"]["pooled"]["f1"]
                step_cur = (round_idx - 1) * num_epochs + epoch
                step_tot = max(total_rounds * num_epochs, step_cur)
                progress_callback(
                    step_cur,
                    step_tot,
                    f"Round {round_idx}/{total_rounds} · Epoch {epoch}/{num_epochs} | "
                    f"Loss={train_loss:.4f} | F1={vp_f1:.4f}",
                )

            if save_best_epoch:
                f1 = rec["val_vs_gt"]["pooled"]["f1"]
                if f1 > best_val_gt_f1:
                    best_val_gt_f1 = f1
                    model.save(self.ckpt_mgr.best_epoch_model_path(round_idx))

            if es_enabled:
                if val_ploss < best_val_ploss - es_min_delta:
                    best_val_ploss = val_ploss
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= es_patience:
                        self.logger.info(
                            f"[R{round_idx:02d} E{epoch:02d}] GT-free early stop triggered "
                            f"(val_pseudo_loss did not improve for {es_patience} epochs)."
                        )
                        return True
            return False

        model.fit(
            store=self.store,
            train_keys=train_keys,
            labels=labels,
            class_weights=class_weights,
            epochs=num_epochs,
            batch_size=int(self.train_cfg["batch_size"]),
            lr=float(self.train_cfg["lr"]),
            lr_schedule=str(self.train_cfg.get("lr_schedule", "cosine")),
            min_lr=float(self.train_cfg.get("min_lr", 1e-6)),
            round_idx=round_idx,
            shuffle_seed=int(self.train_cfg.get("shuffle_seed", 1234)),
            fixed_epoch_shuffle=bool(self.train_cfg.get("fixed_epoch_shuffle", False)),
            drop_last=bool(self.train_cfg.get("drop_last", False)),
            amp=bool(self.train_cfg.get("amp", False)),
            channels_last=bool(self.train_cfg.get("channels_last", False)),
            on_epoch_end=on_epoch_end,
            resume_ckpt=resume_epoch_ckpt,
        )

        self.ckpt_mgr.clear_epoch_checkpoint()
        return epoch_records, acc


class IterativeEngine:
    """Coordinates data loading, iterative PGPLR self-training, checkpointing, and final evaluation."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        store: Optional[PatchStore] = None,
        model_builder: Optional[Callable[..., Any]] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.cfg = cfg
        self.run_dir = make_run_dir(cfg)
        self.logger = setup_logger(self.run_dir / "train.log", name=f"apd_dl.{self.run_dir.name}")
        self.ckpt_mgr = CheckpointManager(
            self.run_dir,
            keep_round_models=bool(cfg["train"].get("keep_round_models", False)),
        )
        self.evaluator = Evaluator(self.logger, cfg["eval"])
        self.progress_callback = progress_callback
        self.cancel_check = cancel_check

        if model_builder is not None:
            self.model_builder = model_builder
            self.device = resolve_device(cfg["train"].get("device", "auto"), touch_torch=False)
        else:
            from training.models import build_model

            self.model_builder = build_model
            self.device = resolve_device(cfg["train"].get("device", "auto"), touch_torch=True)

        save_json(cfg, self.run_dir / "config.json")
        self.logger.info(
            f"APD-DL v{__version__} (modality={cfg['data']['modality']}) | "
            f"run_dir={self.run_dir} | device={self.device}"
        )

        dcfg = cfg["data"]
        if store is not None:
            self.store = store
        else:
            self.store = PatchStore(
                patch_root=dcfg["patch_root"],
                modality=dcfg["modality"],
                regions=dcfg["regions"],
                in_memory=bool(dcfg.get("in_memory", True)),
                local_cache_dir=dcfg.get("local_cache_dir"),
                dataset_name=dcfg.get("dataset_name"),
            )

        if len(self.store) == 0:
            raise RuntimeError(f"No valid SE-V1 patches discovered in {dcfg['patch_root']}")

        self.split = make_split(
            keys=self.store.keys,
            test_ratio=float(dcfg["test_ratio"]),
            val_ratio=float(dcfg["val_ratio"]),
            split_seed=int(dcfg.get("split_seed", 42)),
            split_file=dcfg.get("split_file"),
        )
        save_split(self.split, self.run_dir / "split.json")

        self.train_keys = self.split["train"]
        self.val_keys = self.split["val"]
        self.test_keys = self.split["test"]
        self.train_val_keys = self.train_keys + self.val_keys
        self.all_keys = self.train_keys + self.val_keys + self.test_keys

        if not self.train_keys:
            raise RuntimeError("Training split is empty after stratification")

        self.logger.info(
            f"Split loaded: train={len(self.train_keys)} | val={len(self.val_keys)} | test={len(self.test_keys)}"
        )

        rcfg = cfg["refiner"]
        self.refiner = PGPLRRefiner(
            mode=rcfg["mode"],
            pool_mode=rcfg.get("pool_mode", "candidate_topk"),
            tau_high=rcfg["tau_high"],
            tau_low=rcfg["tau_low"],
            q_high=rcfg["q_high"],
            q_low=rcfg["q_low"],
            top_k_pos=rcfg.get("top_k_pos", 0.015),
            top_k_neg=rcfg.get("top_k_neg", 0.020),
            lock_confident=rcfg["lock_confident"],
            untilt=rcfg["untilt"],
            per_region=rcfg["per_region"],
            adaptive_strategy=rcfg.get("adaptive_strategy", "budget"),
            adaptive_budget_init=rcfg.get("adaptive_budget_init", 0.05),
            adaptive_budget_decay=rcfg.get("adaptive_budget_decay", 0.8),
            otsu_margin=rcfg.get("otsu_margin", 0.05),
            stability_max_std_pos=(
                rcfg.get("stability", {}).get("max_std_pos", 0.08)
                if rcfg.get("stability", {}).get("enabled", False)
                else None
            ),
            stability_max_std_neg=(
                rcfg.get("stability", {}).get("max_std_neg", 0.10)
                if rcfg.get("stability", {}).get("enabled", False)
                else None
            ),
        )
        self.trainer = RoundTrainer(
            store=self.store,
            evaluator=self.evaluator,
            ckpt_mgr=self.ckpt_mgr,
            train_cfg=cfg["train"],
            logger=self.logger,
        )
        self.latest_labels: Dict[str, np.ndarray] = {}

    def _select_quantile_pool(self) -> List[str]:
        pool_mode = self.cfg["refiner"].get("quantile_pool", "train")
        if pool_mode == "train":
            return self.train_keys
        if pool_mode == "train_val":
            return self.train_val_keys
        return self.all_keys

    def _apply_resume(
        self,
    ) -> Tuple[int, Dict[str, np.ndarray], Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        res_cfg = self.cfg["train"].get("resume", {})
        res_dir = res_cfg.get("run_dir")
        if not res_dir:
            return 1, self.store.get_initial_labels(self.all_keys), None, []

        res_path = Path(res_dir)
        res_round = res_cfg.get("round")
        epoch_ckpt = None
        history_rounds: List[Dict[str, Any]] = []

        hist_path = res_path / "history.json"
        if hist_path.exists():
            prev_hist = load_json(hist_path)
            history_rounds = list(prev_hist.get("rounds", []))

        if res_round is None:
            label_files = sorted((res_path / "labels").glob("round_*_labels.npz"))
            if not label_files:
                return 1, self.store.get_initial_labels(self.all_keys), None, []
            res_round = int(label_files[-1].stem.split("_")[1])

        lbl_path = res_path / "labels" / f"round_{res_round:02d}_labels.npz"
        lock_path = res_path / "labels" / f"round_{res_round:02d}_lock.npz"
        labels = CheckpointManager.load_labels(lbl_path)
        if lock_path.exists():
            self.refiner.import_state(CheckpointManager.load_lock_state(lock_path))

        ckpt_path = res_path / "models" / "last_epoch_ckpt.pt"
        if res_cfg.get("epoch") is not None and ckpt_path.exists():
            epoch_ckpt = CheckpointManager.load_epoch_checkpoint(ckpt_path, map_location=self.device)
            start_round = int(epoch_ckpt["round_idx"])
            self.logger.info(f"Resuming mid-round: round={start_round}, epoch={epoch_ckpt['epoch']}")
            return start_round, labels, epoch_ckpt, history_rounds

        start_round = int(res_round) + 1
        self.logger.info(f"Resuming from completed round {res_round} -> starting round {start_round}")
        return start_round, labels, None, history_rounds

    @staticmethod
    def _cleanup_gpu() -> None:
        gc.collect()
        import sys

        if "torch" in sys.modules:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def run(self) -> Dict[str, Any]:
        try:
            return self._run_impl()
        finally:
            close_logger(self.logger)

    def _run_impl(self) -> Dict[str, Any]:
        total_rounds = int(self.cfg["train"]["rounds"])
        base_epochs = int(self.cfg["train"]["epochs"])
        final_epochs = int(self.cfg["train"]["final_epochs"])
        deterministic_cudnn = not bool(self.cfg["train"].get("cudnn_benchmark", False))
        pool_keys = self._select_quantile_pool()
        mode = str(self.cfg["train"].get("mode", "scratch"))
        base_weight = self.cfg["train"].get("base_weight")

        gts = self.store.get_gts(self.all_keys)
        start_round, labels, resume_epoch_ckpt, history_rounds = self._apply_resume()
        self.latest_labels = labels

        stop_cfg = self.cfg.get("stopping", {})
        stop_enabled = bool(stop_cfg.get("enabled", False))
        min_change = float(stop_cfg.get("min_change_ratio", 0.001))
        cons_tol = float(stop_cfg.get("consistency_tol", 1e-6))
        stop_patience = int(stop_cfg.get("patience", 1))
        prev_consistency: Optional[float] = None
        converged_streak = 0

        final_model_path: Optional[Path] = None
        final_mean_bundle = None
        final_weights: Tuple[float, float] = (0.5, 0.5)
        r = start_round

        while r <= total_rounds:
            if self.cancel_check is not None and self.cancel_check():
                raise TrainingCancelledError("训练任务已由用户取消")

            is_final = (r == total_rounds)
            round_epochs = (final_epochs if total_rounds > 1 else base_epochs) if is_final else base_epochs
            self.logger.info(
                f"========== Round {r:02d}/{total_rounds:02d} "
                f"(epochs={round_epochs}, lr_schedule={self.cfg['train'].get('lr_schedule', 'cosine')}) =========="
            )

            pseudo_stats = self.evaluator.log_pseudo_label_status(
                r, labels, gts, self.train_val_keys, self.all_keys
            )

            w_r, w_n = compute_class_weights(labels, self.train_keys, mode=self.cfg["loss"]["mode"])
            final_weights = (w_r, w_n)
            self.logger.info(f"[Round {r:02d} Weights] w_R={w_r:.4f}, w_N={w_n:.4f}")

            set_seed(int(self.cfg["seed"]), deterministic_cudnn=deterministic_cudnn)
            model = self.model_builder(
                self.cfg["model"]["name"],
                device=self.device,
                **self.cfg["model"]["params"],
            )
            if mode == "finetune" and base_weight and os.path.exists(str(base_weight)):
                if hasattr(model, "load_pretrained"):
                    model.load_pretrained(base_weight)
                else:
                    model.load(base_weight)
                self.logger.info(f"[Round {r:02d}] Loaded finetune base_weight: {base_weight}")

            stab_cfg = self.cfg["refiner"].get("stability", {})
            stab_enabled = bool(stab_cfg.get("enabled", False))
            stab_last_k = int(stab_cfg.get("last_k", 4)) if stab_enabled else 0
            epoch_records, temp_acc = self.trainer.train_round(
                model=model,
                round_idx=r,
                total_rounds=total_rounds,
                num_epochs=round_epochs,
                train_keys=self.train_keys,
                val_keys=self.val_keys,
                labels=labels,
                gts=gts,
                class_weights=(w_r, w_n),
                is_final_round=is_final,
                resume_epoch_ckpt=resume_epoch_ckpt if r == start_round else None,
                all_keys=self.all_keys if stab_enabled else None,
                stability_last_k=stab_last_k,
                progress_callback=self.progress_callback,
                cancel_check=self.cancel_check,
            )
            save_json(epoch_records, self.ckpt_mgr.epoch_metrics_dir / f"round_{r:02d}.json")

            model_path = self.ckpt_mgr.round_model_path(r, is_final=is_final)
            model.save(model_path)
            final_model_path = model_path

            bs = int(self.cfg["train"]["batch_size"])
            std_map: Optional[Dict[str, np.ndarray]] = None
            if temp_acc is not None and temp_acc.count > 0:
                all_logits, all_raw_probs, all_q_probs, std_map = temp_acc.finalize()
                mean_pool_std = float(np.mean([np.mean(std_map[k]) for k in pool_keys]))
                self.logger.info(
                    f"[Round {r:02d} Temporal Stability] snapshots={temp_acc.count} | mean_q_std(train)={mean_pool_std:.4f}"
                )
            else:
                all_logits, all_raw_probs = model.predict_logits_and_proba(self.store, self.all_keys, batch_size=bs)
                all_q_probs = self.evaluator.calibrate_predictions(all_raw_probs, (w_r, w_n), all_logits)

            if is_final and stab_enabled and bool(stab_cfg.get("use_mean_for_final", True)) and temp_acc is not None and temp_acc.count > 0:
                final_mean_bundle = (all_logits, all_raw_probs, all_q_probs)
            elif is_final:
                final_mean_bundle = None

            eval_probs = all_q_probs if self.evaluator.prob_space == "q" else all_raw_probs
            r_train_gt = self.evaluator.evaluate_split_gt(f"Round {r:02d} train GT", eval_probs, gts, self.train_keys, 0.5)
            r_val_gt = self.evaluator.evaluate_split_gt(f"Round {r:02d} val GT", eval_probs, gts, self.val_keys, 0.5)
            r_test_gt = self.evaluator.evaluate_split_gt(
                f"Round {r:02d} test GT", eval_probs, gts, self.test_keys, 0.5, log_regions=True
            )
            r_val_pseudo = self.evaluator.evaluate_split_pseudo(
                f"Round {r:02d} val Pseudo",
                eval_probs,
                labels,
                self.val_keys if self.val_keys else self.train_keys,
                0.5,
            )

            refiner_info: Dict[str, Any] = {}
            diff_info: Dict[str, float] = {}
            skip_refine = is_final and bool(self.cfg["train"].get("skip_final_round_refine", True))

            if not skip_refine:
                new_labels, refiner_info = self.refiner.update(
                    labels=labels,
                    probs=all_raw_probs,
                    all_keys=self.all_keys,
                    pool_keys=pool_keys,
                    round_idx=r,
                    class_weights=(w_r, w_n),
                    logits=all_logits,
                    std_map=std_map,
                )
                diff_info = diff_stats(labels, new_labels, all_q_probs, pool_keys)
                stab_msg = ""
                if refiner_info.get("stability_enabled"):
                    stab_msg = (
                        f" | stab_blocked(+/-)="
                        f"{refiner_info.get('stability_blocked_pos', 0)}/{refiner_info.get('stability_cand_pos', 0)}, "
                        f"{refiner_info.get('stability_blocked_neg', 0)}/{refiner_info.get('stability_cand_neg', 0)}"
                    )
                self.logger.info(
                    f"[Round {r:02d} PGPLR ({refiner_info.get('pool_mode', 'paper')})] "
                    f"change_ratio={diff_info['change_ratio']*100:.3f}% | "
                    f"consistency={diff_info['consistency']*100:.2f}% | "
                    f"Q_hi={refiner_info.get('q_hi', 0.0):.4f} (eff={refiner_info.get('eff_hi', 0.0):.4f}) | "
                    f"Q_lo={refiner_info.get('q_lo', 0.0):.4f} (eff={refiner_info.get('eff_lo', 0.0):.4f}){stab_msg}"
                )
                labels = new_labels
                self.latest_labels = labels
                self.ckpt_mgr.save_labels(r, labels)
                if refiner_info.get("pool_mode") == "global_lock":
                    self.ckpt_mgr.save_lock_state(r, self.refiner.export_state())

            round_summary = {
                "round": r,
                "epochs": round_epochs,
                "weights": {"w_R": w_r, "w_N": w_n},
                "pseudo_labels": pseudo_stats,
                "val_pseudo_0.5": r_val_pseudo,
                "train_gt_0.5": r_train_gt,
                "val_gt_0.5": r_val_gt,
                "test_gt_0.5": r_test_gt,
                "refiner": refiner_info,
                "diff_stats": diff_info,
            }
            history_rounds.append(round_summary)
            save_json({"version": __version__, "rounds": history_rounds}, self.run_dir / "history.json")

            del model
            self._cleanup_gpu()

            if stop_enabled and not is_final and diff_info:
                cr = diff_info["change_ratio"]
                cons = diff_info["consistency"]
                cons_ok = (prev_consistency is None) or (cons >= prev_consistency - cons_tol)
                if cr < min_change and cons_ok:
                    converged_streak += 1
                    if converged_streak >= stop_patience and r < total_rounds - 1:
                        self.logger.info(
                            f"Pseudo-labels converged at round {r} (change_ratio={cr:.5f} < {min_change}); "
                            f"jumping directly to final retrain round {total_rounds}."
                        )
                        r = total_rounds
                        prev_consistency = cons
                        continue
                else:
                    converged_streak = 0
                prev_consistency = cons

            r += 1

        assert final_model_path is not None
        final_model = self.model_builder(
            self.cfg["model"]["name"],
            device=self.device,
            **self.cfg["model"]["params"],
        )
        final_model.load(final_model_path)

        if final_mean_bundle is not None:
            f_logits, f_raw_probs, f_q_probs = final_mean_bundle
            self.logger.info("Using last-K temporal mean predictions for Final Evaluation.")
        else:
            bs = int(self.cfg["train"]["batch_size"])
            f_logits, f_raw_probs = final_model.predict_logits_and_proba(self.store, self.all_keys, batch_size=bs)
            f_q_probs = self.evaluator.calibrate_predictions(f_raw_probs, final_weights, f_logits)

        final_eval = self.evaluator.final_evaluate(
            raw_probs=f_raw_probs,
            q_probs=f_q_probs,
            labels=labels,
            gts=gts,
            train_keys=self.train_keys,
            val_keys=self.val_keys,
            test_keys=self.test_keys,
        )

        # Re-save final_model.pt with calibrated metadata so inference knows (w_R, w_N), prob_space, and threshold
        if hasattr(final_model, "save_with_metadata"):
            final_model.save_with_metadata(
                final_model_path,
                extra={
                    "version": __version__,
                    "modality": self.cfg["data"]["modality"],
                    "class_weights": [float(final_weights[0]), float(final_weights[1])],
                    "prob_space": self.cfg["eval"]["prob_space"],
                    "final_threshold": float(final_eval["final_threshold"]),
                    "final_threshold_mode": self.cfg["eval"]["final_threshold"],
                },
            )

        history = {
            "version": __version__,
            "modality": self.cfg["data"]["modality"],
            "run_dir": str(self.run_dir),
            "final_model_path": str(final_model_path),
            "final_weights": {"w_R": final_weights[0], "w_N": final_weights[1]},
            "rounds": history_rounds,
            **final_eval,
        }
        save_json(history, self.run_dir / "history.json")

        if self.cfg.get("local_work_dir"):
            dst = Path(self.cfg["output_dir"]) / self.run_dir.name
            self.logger.info(f"Syncing local run directory to {dst} ...")
            sync_directory(self.run_dir, dst)

        return history


# ==================== Web Pipeline Bridge (SE-V1) ====================

def _export_refined_geotiffs(
    store: PatchStore,
    labels: Dict[str, np.ndarray],
    pseudo_dir: Path,
) -> None:
    """Write refined pseudo-labels back to `{dataset_name}_label_pseudo/` GeoTIFFs when GeoTIFF pairs exist."""
    pair_map = store.pair_paths
    if not pair_map:
        return
    pseudo_dir.mkdir(parents=True, exist_ok=True)
    import rasterio

    for key, (_, lbl_fp, _) in pair_map.items():
        if key not in labels:
            continue
        arr = labels[key].astype(np.uint8)
        if lbl_fp.suffix.lower() in (".tif", ".tiff") and lbl_fp.exists():
            with rasterio.open(lbl_fp) as src:
                prof = src.profile.copy()
            prof.update(count=1, dtype="uint8", compress="lzw")
            out_fp = pseudo_dir / lbl_fp.name
            with rasterio.open(out_fp, "w", **prof) as dst:
                dst.write(arr, 1)
        elif lbl_fp.suffix.lower() == ".npy":
            np.save(pseudo_dir / lbl_fp.name, arr)


def run_apd_dl_pipeline(
    dataset_name: str,
    training_base_dir: str,
    weights_dir: str,
    arch: str = "unet",
    mode: str = "scratch",
    base_weight: Optional[str] = None,
    rounds: int = 11,
    epochs_per_round: int = 9,
    final_epochs: int = 32,
    batch_size: int = 15,
    lr: float = 1e-4,
    lr_schedule: str = "cosine",
    loss_mode: str = "paper",
    refiner_mode: str = "paper",
    pool_mode: str = "candidate_topk",
    tau_high: float = 0.90,
    tau_low: float = 0.10,
    top_k_pos: float = 0.015,
    top_k_neg: float = 0.020,
    quantile_pool: str = "train",
    untilt: bool = True,
    stability_enabled: bool = False,
    prob_space: str = "q",
    final_threshold: str = "0.5",
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
    seed: int = 42,
    device: str = "auto",
    model_builder: Optional[Callable[..., Any]] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Run APD-DL v2.2 SE-V1 closed-loop self-training for Web / API tasks."""
    store = PatchStore(
        patch_root=training_base_dir,
        modality="sev1",
        regions=[dataset_name],
        in_memory=True,
        dataset_name=dataset_name,
    )
    eff_test_ratio = test_ratio if test_ratio > 0.0 else (0.2 if store.has_valid_gt() and len(store) >= 5 else 0.0)
    eff_val_ratio = val_ratio if len(store) >= 2 else 0.0

    cfg = load_config(
        overrides={
            "run_name": f"sev1_{dataset_name}_{arch}",
            "seed": seed,
            "data": {
                "patch_root": training_base_dir,
                "dataset_name": dataset_name,
                "modality": "sev1",
                "regions": [dataset_name],
                "in_memory": True,
                "val_ratio": eff_val_ratio,
                "test_ratio": eff_test_ratio,
                "split_seed": seed,
            },
            "model": {
                "name": arch,
                "params": {
                    "in_channels": 64,
                    "base_channels": 64,
                    "out_channels": 1,
                },
            },
            "train": {
                "mode": mode,
                "base_weight": base_weight,
                "rounds": rounds,
                "epochs": epochs_per_round,
                "final_epochs": final_epochs if rounds > 1 else epochs_per_round,
                "batch_size": batch_size,
                "lr": lr,
                "lr_schedule": lr_schedule,
                "device": device,
                "save_epoch_checkpoint": False,
                "keep_round_models": False,
                "skip_final_round_refine": True,
            },
            "loss": {"mode": loss_mode},
            "refiner": {
                "mode": refiner_mode,
                "pool_mode": pool_mode,
                "tau_high": tau_high,
                "tau_low": tau_low,
                "top_k_pos": top_k_pos,
                "top_k_neg": top_k_neg,
                "quantile_pool": quantile_pool,
                "untilt": untilt,
                "stability": {"enabled": stability_enabled},
            },
            "eval": {
                "prob_space": prob_space,
                "final_threshold": final_threshold,
                "report_both_spaces": True,
            },
            "output_dir": os.path.join(training_base_dir, "runs"),
        }
    )

    engine = IterativeEngine(
        cfg=cfg,
        store=store,
        model_builder=model_builder,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
    )
    history = engine.run()

    # Export refined pseudo-labels if multiple rounds ran
    if rounds > 1 and engine.latest_labels:
        pseudo_dir = Path(training_base_dir) / f"{dataset_name}_label_pseudo"
        _export_refined_geotiffs(store, engine.latest_labels, pseudo_dir)

    # Copy final model into backend/weights/{arch}/ so Prediction Mode discovers it immediately
    arch_weights_dir = Path(weights_dir) / arch
    arch_weights_dir.mkdir(parents=True, exist_ok=True)
    export_name = f"{arch}64_apddl_{dataset_name}_r{rounds}.pth"
    exported_weight_path = arch_weights_dir / export_name
    src_model_path = Path(history["final_model_path"])
    if src_model_path.exists():
        shutil.copy2(src_model_path, exported_weight_path)

    # Choose primary metrics: GT test/val if GT exists, else pseudo-label val metrics
    if history.get("has_gt") and history["final_test"]["pooled"]["tp"] + history["final_test"]["pooled"]["tn"] + history["final_test"]["pooled"]["fp"] + history["final_test"]["pooled"]["fn"] > 0:
        pm = history["final_test"]["pooled"]
        metric_source = "test_gt"
    elif history.get("has_gt") and history["final_val_gt"]["pooled"]["tp"] + history["final_val_gt"]["pooled"]["tn"] > 0:
        pm = history["final_val_gt"]["pooled"]
        metric_source = "val_gt"
    else:
        pm = history["final_val_pseudo"]["pooled"]
        metric_source = "val_pseudo"

    final_metrics = {
        "precision": round(float(pm["precision"]), 4),
        "recall": round(float(pm["recall"]), 4),
        "f1": round(float(pm["f1"]), 4),
        "iou": round(float(pm["iou"]), 4),
        "ioa": round(float(pm["iou"]), 4),
        "oa": round(float(pm["oa"]), 4),
        "source": metric_source,
    }

    last_diff = {}
    for rs in reversed(history["rounds"]):
        if rs.get("diff_stats"):
            last_diff = rs["diff_stats"]
            break

    return {
        "status": "completed",
        "version": __version__,
        "modality": "sev1",
        "arch": arch,
        "mode": mode,
        "rounds": rounds,
        "epochs_per_round": epochs_per_round,
        "final_epochs": final_epochs if rounds > 1 else epochs_per_round,
        "lr_schedule": lr_schedule,
        "pool_mode": pool_mode,
        "prob_space": history["prob_space"],
        "final_threshold": round(float(history["final_threshold"]), 4),
        "final_threshold_mode": history["final_threshold_mode"],
        "final_weights": history["final_weights"],
        "last_pgplr_diff": last_diff,
        "num_patches": len(store),
        "best_model_path": str(exported_weight_path),
        "run_dir": history["run_dir"],
        "final_metrics": final_metrics,
        "round_results": history["rounds"],
        "device": str(engine.device),
    }


# Backward-compatible alias
run_apudl_pipeline = run_apd_dl_pipeline
