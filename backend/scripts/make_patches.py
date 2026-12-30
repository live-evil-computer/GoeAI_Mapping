"""Slice regional SE-V1 GeoTIFFs + pseudo-label + optional GT into non-overlapping 256x256 npz patches."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from training.dataset import sanitize_image


def read_mosaic(tif_paths: List[str]) -> np.ndarray:
    import rasterio
    from rasterio.merge import merge

    if len(tif_paths) == 1:
        with rasterio.open(tif_paths[0]) as src:
            return sanitize_image(src.read())

    srcs = [rasterio.open(p) for p in tif_paths]
    try:
        arr, _ = merge(srcs)
        return sanitize_image(arr)
    finally:
        for s in srcs:
            s.close()


def slice_region(
    region: str,
    modality: str,
    img_paths: List[str],
    label_path: str,
    gt_path: Optional[str],
    out_root: Path,
    patch_size: int = 256,
    stride: int = 256,
) -> int:
    import rasterio

    img = read_mosaic(img_paths)
    with rasterio.open(label_path) as src:
        label = src.read(1).astype(np.uint8)
    if gt_path and Path(gt_path).exists():
        with rasterio.open(gt_path) as src:
            gt = src.read(1).astype(np.uint8)
    else:
        gt = np.full(label.shape, 255, dtype=np.uint8)

    _, h, w = img.shape
    out_dir = out_root / region / modality
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for r in range(0, h - patch_size + 1, stride):
        for c in range(0, w - patch_size + 1, stride):
            patch_img = img[:, r : r + patch_size, c : c + patch_size]
            if not np.any(patch_img != 0):
                continue
            patch_lbl = label[r : r + patch_size, c : c + patch_size]
            patch_gt = gt[r : r + patch_size, c : c + patch_size]

            fp = out_dir / f"{region}_{modality}_r{r:04d}_c{c:04d}.npz"
            np.savez_compressed(
                fp,
                img=patch_img.astype(np.float32),
                label=patch_lbl.astype(np.uint8),
                gt=patch_gt.astype(np.uint8),
                row=np.int32(r),
                col=np.int32(c),
            )
            saved += 1
    return saved


def main() -> None:
    p = argparse.ArgumentParser(description="Build 256x256 SE-V1 npz patches from regional rasters")
    p.add_argument("--config", required=True, help="JSON mapping regions/modalities to GeoTIFF paths")
    p.add_argument("--output-root", required=True, help="Target patch root directory")
    p.add_argument("--patch-size", type=int, default=256)
    p.add_argument("--stride", type=int, default=256)
    args = p.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        spec = json.load(f)

    out_root = Path(args.output_root)
    for item in spec["entries"]:
        img_paths = item["img"] if isinstance(item["img"], list) else [item["img"]]
        cnt = slice_region(
            region=item["region"],
            modality=item.get("modality", "sev1"),
            img_paths=img_paths,
            label_path=item["label"],
            gt_path=item.get("gt"),
            out_root=out_root,
            patch_size=args.patch_size,
            stride=args.stride,
        )
        print(f"{item['region']}/{item.get('modality', 'sev1')}: saved {cnt} patches")


if __name__ == "__main__":
    main()
