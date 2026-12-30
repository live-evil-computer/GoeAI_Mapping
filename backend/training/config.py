"""Configuration schema, deep-merge, validation, and CLI overrides for APD-DL v2.2 (SE-V1 default)."""

from __future__ import annotations

import copy
import datetime
import json
from pathlib import Path
from typing import Any, Dict, Optional

from training import __version__


DEFAULTS: Dict[str, Any] = {
    "version": __version__,
    "run_name": "apd_dl_sev1_run",
    "seed": 42,
    "data": {
        "patch_root": "training_data",
        "local_cache_dir": None,
        "dataset_name": None,
        "modality": "sev1",  # Locked/defaulted to Satellite Embedding V1 (64 bands)
        "regions": ["CA", "HLJ", "JPN", "KOR"],
        "in_memory": True,
        "test_ratio": 0.3,
        "val_ratio": 0.3,
        "split_seed": 42,
        "split_file": None,
    },
    "model": {
        "name": "unet",
        "params": {
            "in_channels": 64,  # SE-V1 64-band embedding (A00~A63)
            "base_channels": 64,
            "out_channels": 1,  # 1-channel logit (set 2 only for legacy compat)
        },
    },
    "train": {
        "mode": "scratch",  # "scratch" | "finetune"
        "base_weight": None,
        "rounds": 11,
        "epochs": 9,
        "final_epochs": 32,
        "batch_size": 15,
        "lr": 1e-4,
        "lr_schedule": "cosine",  # "cosine" (recommended) | "none" (constant lr)
        "min_lr": 1e-6,
        "drop_last": False,
        "device": "auto",
        "amp": False,
        "channels_last": False,
        "cudnn_benchmark": False,
        "shuffle_seed": 1234,
        "fixed_epoch_shuffle": False,
        "eval_every_n_epochs": 1,
        "final_eval_every_n_epochs": 4,
        "keep_round_models": False,
        "save_epoch_checkpoint": True,
        "save_best_epoch": False,  # WARNING: uses val GT if True (oracle only)
        "select_final": "last",
        "skip_final_round_refine": True,
        "round_early_stop": {
            "enabled": False,  # GT-free: monitors val pseudo-label loss
            "patience": 3,
            "min_delta": 1e-4,
        },
        "resume": {
            "run_dir": None,
            "round": None,
            "epoch": None,
            "use_model_weights": False,
            "model": None,
        },
    },
    "loss": {
        "mode": "paper",  # "paper" | "unweighted" | "legacy"
    },
    "refiner": {
        "mode": "paper",  # "paper" | "legacy" | "adaptive" | "threshold"
        "pool_mode": "candidate_topk",  # "candidate_topk" (recommended) | "global_lock" (legacy paper)
        "tau_high": 0.90,
        "tau_low": 0.10,
        "q_high": 0.90,
        "q_low": 0.10,
        "top_k_pos": 0.015,
        "top_k_neg": 0.020,
        "lock_confident": True,
        "untilt": True,
        "per_region": False,
        "quantile_pool": "train",  # "train" (strict) | "train_val" | "all" (legacy)
        "adaptive_strategy": "budget",  # "budget" | "otsu"
        "adaptive_budget_init": 0.05,
        "adaptive_budget_decay": 0.8,
        "otsu_margin": 0.05,
        "stability": {
            "enabled": False,
            "last_k": 4,
            "max_std_pos": 0.08,
            "max_std_neg": 0.10,
            "use_mean_for_final": True,
        },
    },
    "stopping": {
        "enabled": False,
        "min_change_ratio": 0.001,
        "consistency_tol": 1e-6,
        "patience": 1,
    },
    "eval": {
        "prob_space": "q",  # "q" (calibrated, recommended) | "p" (raw tilted)
        "final_threshold": "0.5",  # "0.5" | "li"
        "report_both_spaces": True,
    },
    "output_dir": "training_data/runs",
    "local_work_dir": None,
}


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override dict into a copy of base."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def validate_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validate critical invariants and normalize legacy keys."""
    cfg = copy.deepcopy(cfg)

    m_params = cfg["model"]["params"]
    if "num_classes" in m_params and "out_channels" not in m_params:
        m_params["out_channels"] = m_params["num_classes"]

    if cfg["train"]["rounds"] < 1:
        raise ValueError("train.rounds must be >= 1")
    if cfg["train"]["epochs"] < 1 or cfg["train"]["final_epochs"] < 1:
        raise ValueError("train.epochs and train.final_epochs must be >= 1")
    if cfg["train"]["batch_size"] < 1:
        raise ValueError("train.batch_size must be >= 1")

    lr_sched = cfg["train"].get("lr_schedule", "cosine")
    if lr_sched not in ("cosine", "none"):
        raise ValueError(f"Invalid train.lr_schedule: {lr_sched}")

    loss_mode = cfg["loss"].get("mode", "paper")
    if loss_mode not in ("paper", "unweighted", "legacy"):
        raise ValueError(f"Invalid loss.mode: {loss_mode}")

    pool = cfg["refiner"]["quantile_pool"]
    if pool not in ("train", "train_val", "all"):
        raise ValueError(f"Invalid refiner.quantile_pool: {pool}")

    pool_mode = cfg["refiner"].get("pool_mode", "candidate_topk")
    if pool_mode not in ("candidate_topk", "global_lock"):
        raise ValueError(f"Invalid refiner.pool_mode: {pool_mode}")

    if not (0.0 < float(cfg["refiner"].get("top_k_pos", 0.015)) <= 0.5):
        raise ValueError("refiner.top_k_pos must be in (0, 0.5]")
    if not (0.0 < float(cfg["refiner"].get("top_k_neg", 0.020)) <= 0.5):
        raise ValueError("refiner.top_k_neg must be in (0, 0.5]")

    stab = cfg["refiner"].get("stability", {})
    if int(stab.get("last_k", 4)) < 1:
        raise ValueError("refiner.stability.last_k must be >= 1")

    space = cfg["eval"]["prob_space"]
    if space not in ("q", "p"):
        raise ValueError(f"Invalid eval.prob_space: {space}")

    thr = str(cfg["eval"]["final_threshold"]).lower()
    if thr not in ("0.5", "li"):
        raise ValueError(f"Invalid eval.final_threshold: {thr}")
    cfg["eval"]["final_threshold"] = thr

    if not (0.0 <= float(cfg["data"]["test_ratio"]) < 1.0):
        raise ValueError("data.test_ratio must be in [0, 1)")
    if not (0.0 <= float(cfg["data"]["val_ratio"]) < 1.0):
        raise ValueError("data.val_ratio must be in [0, 1)")

    cfg["version"] = __version__
    return cfg


def load_config(
    path: Optional[str | Path] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load JSON config merged onto DEFAULTS, apply overrides, and validate."""
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        with open(path, "r", encoding="utf-8") as f:
            user_cfg = json.load(f)
        cfg = deep_merge(cfg, user_cfg)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return validate_config(cfg)


def make_run_dir(cfg: Dict[str, Any], timestamp: Optional[str] = None) -> Path:
    """Create timestamped run directory (local staging if configured)."""
    ts = timestamp or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    folder_name = f"{cfg['run_name']}_{ts}"
    root = Path(cfg["local_work_dir"] or cfg["output_dir"])
    run_dir = root / folder_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir
