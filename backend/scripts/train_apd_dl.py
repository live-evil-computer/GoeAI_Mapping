"""CLI entrypoint for APD-DL v2.2 strictly GT-free iterative training (SE-V1 default)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from training.config import load_config
from training.trainer import IterativeEngine


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="APD-DL v2.2 strictly GT-free iterative training (SE-V1)")
    p.add_argument("--config", type=str, default=None, help="Path to JSON config file")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--patch-root", type=str, default=None)
    p.add_argument("--dataset-name", type=str, default=None, help="Optional web dataset name under patch_root")
    p.add_argument("--local-cache-dir", type=str, default=None)
    p.add_argument("--local-work-dir", type=str, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--modality", type=str, default=None, help="Modality (default: sev1)")
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--final-epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--amp", action="store_true", help="Enable AMP fp16 mixed precision on CUDA")
    p.add_argument("--channels-last", action="store_true", help="Enable NHWC memory format on CUDA")
    p.add_argument("--cudnn-benchmark", action="store_true", help="Enable cuDNN autotuner")
    p.add_argument("--resume-dir", type=str, default=None)
    p.add_argument("--resume-round", type=int, default=None)
    p.add_argument("--resume-epoch", type=int, default=None)
    return p.parse_args()


def build_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    ov: Dict[str, Any] = {}
    if args.run_name is not None:
        ov["run_name"] = args.run_name
    if args.seed is not None:
        ov["seed"] = args.seed
    if args.output_dir is not None:
        ov["output_dir"] = args.output_dir
    if args.local_work_dir is not None:
        ov["local_work_dir"] = args.local_work_dir

    data_ov: Dict[str, Any] = {}
    if args.patch_root is not None:
        data_ov["patch_root"] = args.patch_root
    if args.dataset_name is not None:
        data_ov["dataset_name"] = args.dataset_name
    if args.local_cache_dir is not None:
        data_ov["local_cache_dir"] = args.local_cache_dir
    if args.modality is not None:
        data_ov["modality"] = args.modality
    if data_ov:
        ov["data"] = data_ov

    train_ov: Dict[str, Any] = {}
    if args.rounds is not None:
        train_ov["rounds"] = args.rounds
    if args.epochs is not None:
        train_ov["epochs"] = args.epochs
    if args.final_epochs is not None:
        train_ov["final_epochs"] = args.final_epochs
    if args.batch_size is not None:
        train_ov["batch_size"] = args.batch_size
    if args.amp:
        train_ov["amp"] = True
    if args.channels_last:
        train_ov["channels_last"] = True
    if args.cudnn_benchmark:
        train_ov["cudnn_benchmark"] = True
    if args.resume_dir is not None:
        train_ov["resume"] = {
            "run_dir": args.resume_dir,
            "round": args.resume_round,
            "epoch": args.resume_epoch,
        }
    if train_ov:
        ov["train"] = train_ov

    return ov


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, overrides=build_overrides(args))
    engine = IterativeEngine(cfg)
    engine.run()


if __name__ == "__main__":
    main()
