"""Checkpointing for round-level and epoch-level resume without bloated storage writes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


def _encode_key(key: str) -> str:
    return key.replace("/", "__SLASH__")


def _decode_key(encoded: str) -> str:
    return encoded.replace("__SLASH__", "/")


class CheckpointManager:
    """Manages labels, PGPLR lock masks, round models, and mid-round epoch checkpoints."""

    def __init__(self, run_dir: str | Path, keep_round_models: bool = False) -> None:
        self.run_dir = Path(run_dir)
        self.keep_round_models = bool(keep_round_models)
        self.models_dir = self.run_dir / "models"
        self.labels_dir = self.run_dir / "labels"
        self.epoch_metrics_dir = self.run_dir / "epoch_metrics"
        for d in (self.models_dir, self.labels_dir, self.epoch_metrics_dir):
            d.mkdir(parents=True, exist_ok=True)

    def save_labels(self, round_idx: int, labels: Dict[str, np.ndarray]) -> Path:
        path = self.labels_dir / f"round_{round_idx:02d}_labels.npz"
        payload = {_encode_key(k): v.astype(np.uint8) for k, v in labels.items()}
        np.savez_compressed(path, **payload)
        return path

    @staticmethod
    def load_labels(path: str | Path) -> Dict[str, np.ndarray]:
        with np.load(path, allow_pickle=False) as data:
            return {_decode_key(k): data[k].astype(np.uint8) for k in data.files}

    def save_lock_state(self, round_idx: int, state: Dict[str, Dict[str, np.ndarray]]) -> Path:
        path = self.labels_dir / f"round_{round_idx:02d}_lock.npz"
        payload: Dict[str, np.ndarray] = {}
        for k, arr in state.get("locked_rice", {}).items():
            payload[f"rice::{_encode_key(k)}"] = arr.astype(np.uint8)
        for k, arr in state.get("locked_noni", {}).items():
            payload[f"noni::{_encode_key(k)}"] = arr.astype(np.uint8)
        np.savez_compressed(path, **payload)
        return path

    @staticmethod
    def load_lock_state(path: str | Path) -> Dict[str, Dict[str, np.ndarray]]:
        locked_rice: Dict[str, np.ndarray] = {}
        locked_noni: Dict[str, np.ndarray] = {}
        with np.load(path, allow_pickle=False) as data:
            for k in data.files:
                if k.startswith("rice::"):
                    locked_rice[_decode_key(k[6:])] = data[k].astype(bool)
                elif k.startswith("noni::"):
                    locked_noni[_decode_key(k[6:])] = data[k].astype(bool)
        return {"locked_rice": locked_rice, "locked_noni": locked_noni}

    def round_model_path(self, round_idx: int, is_final: bool = False) -> Path:
        if is_final:
            return self.models_dir / "final_model.pt"
        if self.keep_round_models:
            return self.models_dir / f"round_{round_idx:02d}.pt"
        return self.models_dir / "latest_round.pt"

    def best_epoch_model_path(self, round_idx: int) -> Path:
        return self.models_dir / f"round_{round_idx:02d}_best_epoch.pt"

    def epoch_checkpoint_path(self) -> Path:
        return self.models_dir / "last_epoch_ckpt.pt"

    def save_epoch_checkpoint(
        self,
        model: Any,
        optimizer: Any,
        scaler: Any,
        round_idx: int,
        epoch: int,
        class_weights: Tuple[float, float],
        scheduler: Optional[Any] = None,
    ) -> Path:
        import torch

        path = self.epoch_checkpoint_path()
        ckpt = {
            "round_idx": int(round_idx),
            "epoch": int(epoch),
            "class_weights": [float(class_weights[0]), float(class_weights[1])],
            "model_params": getattr(model, "params", {}),
            "model_state_dict": model.net.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        }
        torch.save(ckpt, path)
        return path

    @staticmethod
    def load_epoch_checkpoint(path: str | Path, map_location: str = "cpu") -> Dict[str, Any]:
        import torch

        return torch.load(path, map_location=map_location, weights_only=False)

    def clear_epoch_checkpoint(self) -> None:
        p = self.epoch_checkpoint_path()
        if p.exists():
            p.unlink()
