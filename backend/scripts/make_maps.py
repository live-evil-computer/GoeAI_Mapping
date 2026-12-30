"""Full-scene sliding-window SE-V1 inference (stride=128 overlap average) with sanitize_image and q-space untilt."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Tuple

import numpy as np

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from training.dataset import sanitize_image
from training.losses import untilt_logits
from training.models import build_model
from training.utils import load_json, resolve_device


def sliding_window_predict(
    model,
    img_chw: np.ndarray,
    class_weights: Tuple[float, float],
    patch_size: int = 256,
    stride: int = 128,
    prob_space: str = "q",
    batch_size: int = 16,
) -> np.ndarray:
    """Run overlap-averaged sliding-window inference on a sanitized (C, H, W) SE-V1 raster."""
    import torch

    img = sanitize_image(img_chw)
    c, h, w = img.shape

    pad_h = max(0, patch_size - h) if h < patch_size else (stride - (h - patch_size) % stride) % stride
    pad_w = max(0, patch_size - w) if w < patch_size else (stride - (w - patch_size) % stride) % stride
    padded = np.pad(img, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    _, ph, pw = padded.shape

    acc = np.zeros((ph, pw), dtype=np.float64)
    cnt = np.zeros((ph, pw), dtype=np.float64)

    coords = [
        (r, col)
        for r in range(0, ph - patch_size + 1, stride)
        for col in range(0, pw - patch_size + 1, stride)
    ]

    model.net.eval()
    w_r, w_n = class_weights
    with torch.no_grad():
        for i in range(0, len(coords), batch_size):
            batch_coords = coords[i : i + batch_size]
            batch = np.stack(
                [padded[:, r : r + patch_size, col : col + patch_size] for r, col in batch_coords],
                axis=0,
            )
            x_t = torch.from_numpy(batch).to(model.device)
            out = model.net(x_t)
            z = model._extract_rice_logit(out).float().cpu().numpy()
            if prob_space == "q":
                probs = untilt_logits(z, w_r, w_n)
            else:
                probs = (1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))).astype(np.float32)

            for idx, (r, col) in enumerate(batch_coords):
                acc[r : r + patch_size, col : col + patch_size] += probs[idx]
                cnt[r : r + patch_size, col : col + patch_size] += 1.0

    prob_map = (acc / np.maximum(cnt, 1.0))[:h, :w].astype(np.float32)
    return prob_map


def main() -> None:
    p = argparse.ArgumentParser(description="Generate full-scene SE-V1 rice probability & binary GeoTIFFs")
    p.add_argument("--run-dir", required=True, help="Completed APD-DL v2.2 run directory")
    p.add_argument("--input-tif", required=True, help="Full-scene 64-band SE-V1 GeoTIFF")
    p.add_argument("--out-prefix", required=True, help="Output prefix (writes _prob.tif and _rice01.tif)")
    p.add_argument("--stride", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    import rasterio

    run_dir = Path(args.run_dir)
    cfg = load_json(run_dir / "config.json")
    hist = load_json(run_dir / "history.json")

    device = resolve_device(args.device, touch_torch=True)
    model = build_model(cfg["model"]["name"], device=device, **cfg["model"]["params"])
    model.load(run_dir / "models" / "final_model.pt")

    fw = hist["final_weights"]
    thr = float(hist["final_threshold"])
    prob_space = hist.get("prob_space", "q")

    with rasterio.open(args.input_tif) as src:
        img = sanitize_image(src.read())
        profile = src.profile.copy()

    prob = sliding_window_predict(
        model=model,
        img_chw=img,
        class_weights=(fw["w_R"], fw["w_N"]),
        stride=args.stride,
        prob_space=prob_space,
        batch_size=args.batch_size,
    )
    rice01 = (prob > thr).astype(np.uint8)

    prob_path = Path(f"{args.out_prefix}_prob.tif")
    bin_path = Path(f"{args.out_prefix}_rice01.tif")
    prob_path.parent.mkdir(parents=True, exist_ok=True)

    p_prof = profile.copy()
    p_prof.update(count=1, dtype="float32", compress="lzw")
    with rasterio.open(prob_path, "w", **p_prof) as dst:
        dst.write(prob, 1)

    b_prof = profile.copy()
    b_prof.update(count=1, dtype="uint8", compress="lzw")
    with rasterio.open(bin_path, "w", **b_prof) as dst:
        dst.write(rice01, 1)

    print(f"Wrote {prob_path} and {bin_path} (space={prob_space}, thr={thr:.4f})")


if __name__ == "__main__":
    main()
