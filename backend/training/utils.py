"""Utility helpers: determinism, device resolution, logging, JSON I/O, directory sync."""

from __future__ import annotations

import json
import logging
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np


def set_seed(seed: int, deterministic_cudnn: bool = True, touch_torch: bool = False) -> None:
    """Set Python, NumPy, and (optionally / if already imported) PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if touch_torch or "torch" in sys.modules:
        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = deterministic_cudnn
            torch.backends.cudnn.benchmark = not deterministic_cudnn
        except ImportError:
            pass


def resolve_device(device_spec: str = "auto", touch_torch: bool = False) -> str:
    """Resolve 'auto' to 'cuda' if available else 'cpu'."""
    if device_spec != "auto":
        return device_spec
    if touch_torch or "torch" in sys.modules:
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    return "cpu"


def setup_logger(log_path: Optional[str | Path] = None, name: str = "apd_dl") -> logging.Logger:
    """Create a clean stdout + optional file logger without duplicate handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    for h in list(logger.handlers):
        try:
            h.close()
        except Exception:
            pass
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def close_logger(logger: Optional[logging.Logger]) -> None:
    """Close and detach FileHandlers (prevents Windows WinError 32 file locks on train.log)."""
    if logger is None:
        return
    for h in list(logger.handlers):
        if isinstance(h, logging.FileHandler):
            try:
                h.flush()
                h.close()
            except Exception:
                pass
            logger.removeHandler(h)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sync_directory(src: str | Path, dst: str | Path) -> Path:
    """Copy a local run directory to persistent storage."""
    src_p = Path(src)
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    if src_p.resolve() == dst_p.resolve():
        return dst_p
    shutil.copytree(src_p, dst_p, dirs_exist_ok=True)
    return dst_p
