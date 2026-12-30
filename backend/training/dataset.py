"""Data sanitization, unified PatchStore (npz + web GeoTIFF/NPY, SE-V1 64-band), and stratified splitting."""

from __future__ import annotations

import logging
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from training.utils import load_json, save_json

logger = logging.getLogger(__name__)

PATCH_SIZE = 256
IN_CHANNELS = 64  # Satellite Embedding V1 (A00~A63)


@dataclass
class Sample:
    key: str
    region: str
    img: np.ndarray    # (C, H, W) float32, sanitized (C=64 for SE-V1)
    label: np.ndarray  # (H, W) uint8, 0/1/2
    gt: np.ndarray     # (H, W) uint8, 0/1/255 (255 = ignore / no GT)
    row: int = 0
    col: int = 0


def sanitize_image(img: np.ndarray) -> np.ndarray:
    """Replace NaN/Inf per band with that band's finite median (0.0 if all non-finite).

    Works on (C, H, W) or (H, W) arrays and returns a float32 array guaranteed to be 100% finite.
    """
    arr = np.asarray(img, dtype=np.float32)
    if np.isfinite(arr).all():
        return arr

    out = arr.copy()
    if out.ndim == 2:
        finite = np.isfinite(out)
        fill = float(np.median(out[finite])) if finite.any() else 0.0
        out[~finite] = fill
        return out

    if out.ndim == 3:
        for c in range(out.shape[0]):
            band = out[c]
            finite = np.isfinite(band)
            if not finite.all():
                fill = float(np.median(band[finite])) if finite.any() else 0.0
                band[~finite] = fill
        return out

    raise ValueError(f"sanitize_image expects 2D or 3D array, got shape {out.shape}")


def key_to_region(key: str) -> str:
    """Extract region prefix from patch key like 'CA/CA_sev1_r0000_c0000'."""
    return key.split("/", 1)[0] if "/" in key else "WEB"


def ensure_local_cache(
    patch_root: str | Path,
    local_cache_dir: Optional[str | Path],
    regions: Sequence[str],
    modality: str,
) -> Path:
    """Optionally mirror patch npz files from network/Drive storage to local disk."""
    src_root = Path(patch_root)
    if not local_cache_dir:
        return src_root

    dst_root = Path(local_cache_dir)
    for region in regions:
        src_dir = src_root / region / modality
        dst_dir = dst_root / region / modality
        if not src_dir.exists():
            continue
        dst_dir.mkdir(parents=True, exist_ok=True)
        for fp in src_dir.glob("*.npz"):
            target = dst_dir / fp.name
            if not target.exists() or target.stat().st_size != fp.stat().st_size:
                shutil.copy2(fp, target)
    return dst_root


def _read_raster_or_npy(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    import rasterio

    with rasterio.open(path) as src:
        arr = src.read()
    return arr


class PatchStore:
    """Unified loader for APD-DL regional `.npz` patches AND web `training_data/{dataset}` GeoTIFF/NPY patches.

    Supported layouts:
    1. APD-DL v2.2 layout:
       `<patch_root>/<region>/<modality>/*.npz` (default `modality="sev1"`)
    2. Web dataset `.npz` layout:
       `<patch_root>/<dataset_name>_npz/*.npz`
    3. Web dataset GeoTIFF / NPY pair layout:
       `<patch_root>/<dataset_name>_image_patches/image_XXXX.tif|.npy` +
       `<patch_root>/<dataset_name>_label_patches/label_XXXX.tif|.npy` +
       optional `<patch_root>/<dataset_name>_gt_patches/gt_XXXX.tif|.npy`
    """

    def __init__(
        self,
        patch_root: str | Path,
        modality: str = "sev1",
        regions: Sequence[str] = ("CA", "HLJ", "JPN", "KOR"),
        in_memory: bool = True,
        local_cache_dir: Optional[str | Path] = None,
        dataset_name: Optional[str] = None,
        image_paths: Optional[Sequence[str | Path]] = None,
        label_paths: Optional[Sequence[str | Path]] = None,
        gt_paths: Optional[Sequence[str | Path]] = None,
    ) -> None:
        self.modality = modality
        self.regions = list(regions)
        self.in_memory = in_memory
        self.dataset_name = dataset_name

        self._npz_paths: Dict[str, Path] = {}
        self._pair_paths: Dict[str, Tuple[Path, Path, Optional[Path]]] = {}
        self._cache: Dict[str, Sample] = {}

        if image_paths is not None and label_paths is not None:
            self.root = Path(patch_root)
            self._register_explicit_pairs(image_paths, label_paths, gt_paths, region=dataset_name or "WEB")
        else:
            self.root = ensure_local_cache(patch_root, local_cache_dir, regions, modality)
            self._discover()

        if self.in_memory:
            self._preload_all()

    def _register_explicit_pairs(
        self,
        image_paths: Sequence[str | Path],
        label_paths: Sequence[str | Path],
        gt_paths: Optional[Sequence[str | Path]],
        region: str,
    ) -> None:
        if len(image_paths) != len(label_paths):
            raise ValueError(f"image_paths ({len(image_paths)}) != label_paths ({len(label_paths)})")
        for idx, (ip, lp) in enumerate(zip(image_paths, label_paths)):
            ip_p = Path(ip)
            lp_p = Path(lp)
            gp_p = Path(gt_paths[idx]) if (gt_paths and idx < len(gt_paths) and gt_paths[idx]) else None
            stem = ip_p.stem
            key = f"{region}/{stem}"
            self._pair_paths[key] = (ip_p, lp_p, gp_p)

    def _discover(self) -> None:
        # 1. If dataset_name is provided (Web mode), check {dataset_name}_npz first, then {dataset_name}_image_patches
        if self.dataset_name:
            web_npz_dir = self.root / f"{self.dataset_name}_npz"
            if web_npz_dir.exists():
                npzs = sorted(web_npz_dir.glob("*.npz"))
                if npzs:
                    for fp in npzs:
                        key = f"{self.dataset_name}/{fp.stem}"
                        self._npz_paths[key] = fp
                    return

            img_dir = self.root / f"{self.dataset_name}_image_patches"
            lbl_dir = self.root / f"{self.dataset_name}_label_patches"
            gt_dir = self.root / f"{self.dataset_name}_gt_patches"
            if img_dir.exists() and lbl_dir.exists():
                for img_fp in sorted(img_dir.iterdir()):
                    if not (img_fp.name.startswith("image_") and img_fp.suffix.lower() in (".tif", ".tiff", ".npy")):
                        continue
                    fid = img_fp.stem.split("_", 1)[1]
                    lbl_fp = lbl_dir / f"label_{fid}{img_fp.suffix}"
                    if not lbl_fp.exists():
                        alt_ext = ".npy" if img_fp.suffix.lower() != ".npy" else ".tif"
                        lbl_fp = lbl_dir / f"label_{fid}{alt_ext}"
                    if not lbl_fp.exists():
                        continue
                    gt_fp: Optional[Path] = None
                    if gt_dir.exists():
                        for cand_name in (f"gt_{fid}{img_fp.suffix}", f"gt_{fid}.tif", f"gt_{fid}.npy", f"label_{fid}.tif"):
                            cand = gt_dir / cand_name
                            if cand.exists():
                                gt_fp = cand
                                break
                    key = f"{self.dataset_name}/{img_fp.stem}"
                    self._pair_paths[key] = (img_fp, lbl_fp, gt_fp)
                if self._pair_paths:
                    return

        # 2. Standard APD-DL v2.2 layout: <root>/<region>/<modality>/*.npz
        for region in self.regions:
            rdir = self.root / region / self.modality
            if not rdir.exists():
                continue
            for fp in sorted(rdir.glob("*.npz")):
                key = f"{region}/{fp.stem}"
                self._npz_paths[key] = fp

        # 3. Fallback: direct *.npz inside patch_root
        if not self._npz_paths and not self._pair_paths and self.root.exists():
            for fp in sorted(self.root.glob("*.npz")):
                reg = fp.stem.split("_", 1)[0] or "WEB"
                self._npz_paths[f"{reg}/{fp.stem}"] = fp

    def _load_one(self, key: str) -> Sample:
        if key in self._npz_paths:
            fp = self._npz_paths[key]
            with np.load(fp, allow_pickle=False) as data:
                img = sanitize_image(data["img"])
                label = np.asarray(data["label"], dtype=np.uint8)
                if "gt" in data:
                    gt = np.asarray(data["gt"], dtype=np.uint8)
                else:
                    gt = np.full(label.shape, 255, dtype=np.uint8)
                row = int(data["row"]) if "row" in data else 0
                col = int(data["col"]) if "col" in data else 0
            return Sample(
                key=key,
                region=key_to_region(key),
                img=img,
                label=label,
                gt=gt,
                row=row,
                col=col,
            )

        ip_p, lp_p, gp_p = self._pair_paths[key]
        raw_img = _read_raster_or_npy(ip_p)
        if raw_img.ndim == 2:
            raw_img = raw_img[np.newaxis, :, :]
        img = sanitize_image(raw_img)

        raw_lbl = _read_raster_or_npy(lp_p)
        if raw_lbl.ndim == 3:
            raw_lbl = raw_lbl[0]
        label = np.asarray(raw_lbl, dtype=np.uint8)

        if gp_p is not None and gp_p.exists():
            raw_gt = _read_raster_or_npy(gp_p)
            if raw_gt.ndim == 3:
                raw_gt = raw_gt[0]
            gt = np.asarray(raw_gt, dtype=np.uint8)
        else:
            gt = np.full(label.shape, 255, dtype=np.uint8)

        return Sample(
            key=key,
            region=key_to_region(key),
            img=img,
            label=label,
            gt=gt,
            row=0,
            col=0,
        )

    def _preload_all(self) -> None:
        for key in self.keys:
            self._cache[key] = self._load_one(key)

    @property
    def keys(self) -> List[str]:
        if self._npz_paths:
            return list(self._npz_paths.keys())
        return list(self._pair_paths.keys())

    @property
    def pair_paths(self) -> Dict[str, Tuple[Path, Path, Optional[Path]]]:
        return dict(self._pair_paths)

    def __len__(self) -> int:
        return len(self._npz_paths) + len(self._pair_paths)

    def get(self, key: str) -> Sample:
        if key in self._cache:
            return self._cache[key]
        return self._load_one(key)

    def get_initial_labels(self, keys: Optional[Sequence[str]] = None) -> Dict[str, np.ndarray]:
        target_keys = keys if keys is not None else self.keys
        return {k: self.get(k).label.copy() for k in target_keys}

    def get_gts(self, keys: Optional[Sequence[str]] = None) -> Dict[str, np.ndarray]:
        target_keys = keys if keys is not None else self.keys
        return {k: self.get(k).gt for k in target_keys}

    def has_valid_gt(self, keys: Optional[Sequence[str]] = None) -> bool:
        target_keys = keys if keys is not None else self.keys
        for k in target_keys:
            if np.any(self.get(k).gt != 255):
                return True
        return False


def make_split(
    keys: Sequence[str],
    test_ratio: float = 0.3,
    val_ratio: float = 0.3,
    split_seed: int = 42,
    split_file: Optional[str | Path] = None,
) -> Dict[str, List[str]]:
    """Deterministic region-stratified train/val/test split (or load existing split.json).

    Gracefully handles small single-region web datasets (e.g. 1..4 patches) and `test_ratio=0.0`.
    """
    if split_file is not None and Path(split_file).exists():
        loaded = load_json(split_file)
        return {
            "train": list(loaded["train"]),
            "val": list(loaded["val"]),
            "test": list(loaded["test"]),
        }

    by_region: Dict[str, List[str]] = {}
    for k in sorted(keys):
        by_region.setdefault(key_to_region(k), []).append(k)

    train_keys: List[str] = []
    val_keys: List[str] = []
    test_keys: List[str] = []

    for region in sorted(by_region.keys()):
        rkeys = list(by_region[region])
        rng = random.Random(split_seed + sum(ord(c) for c in region))
        rng.shuffle(rkeys)

        n = len(rkeys)
        if test_ratio > 0.0 and n >= 3:
            n_test = int(round(n * test_ratio))
            n_test = min(max(n_test, 1), n - 2)
        else:
            n_test = 0
        test_part = rkeys[:n_test]
        rem = rkeys[n_test:]

        if val_ratio > 0.0 and len(rem) >= 2:
            n_val = int(round(len(rem) * val_ratio))
            n_val = min(max(n_val, 1), len(rem) - 1)
        else:
            n_val = 0
        val_part = rem[:n_val]
        train_part = rem[n_val:]

        train_keys.extend(sorted(train_part))
        val_keys.extend(sorted(val_part))
        test_keys.extend(sorted(test_part))

    return {"train": train_keys, "val": val_keys, "test": test_keys}


def save_split(split: Dict[str, List[str]], path: str | Path) -> None:
    save_json(split, path)


# ==================== Web Backward-Compatibility Helpers ====================

def scan_dataset_patches(
    dataset_name: str,
    base_dir: str,
    pseudo_version: str = "original",
) -> Tuple[List[str], List[str]]:
    """Scan web training dataset image/label directories and return matched file paths."""
    npz_dir = os.path.join(base_dir, f"{dataset_name}_npz")
    img_dir = os.path.join(base_dir, f"{dataset_name}_image_patches")
    lbl_dir = os.path.join(base_dir, f"{dataset_name}_label_patches")

    if pseudo_version == "pseudo":
        pseudo_dir = os.path.join(base_dir, f"{dataset_name}_label_pseudo")
        if os.path.exists(pseudo_dir):
            lbl_dir = pseudo_dir

    if os.path.exists(img_dir) and os.path.exists(lbl_dir):
        image_files = sorted(
            f for f in os.listdir(img_dir)
            if f.startswith("image_") and (f.endswith(".tif") or f.endswith(".npy"))
        )
        img_paths, lbl_paths = [], []
        for f in image_files:
            stem, ext = os.path.splitext(f)
            fid = stem.split("_", 1)[1]
            lbl_path = os.path.join(lbl_dir, f"label_{fid}{ext}")
            if not os.path.exists(lbl_path):
                alt_ext = ".npy" if ext != ".npy" else ".tif"
                lbl_path = os.path.join(lbl_dir, f"label_{fid}{alt_ext}")
            img_path = os.path.join(img_dir, f)
            if os.path.exists(img_path) and os.path.exists(lbl_path):
                img_paths.append(img_path)
                lbl_paths.append(lbl_path)
        if img_paths:
            logger.info(f"Scanned {dataset_name}: {len(img_paths)} valid patches")
            return img_paths, lbl_paths

    if os.path.exists(npz_dir):
        npzs = sorted(
            os.path.join(npz_dir, f) for f in os.listdir(npz_dir) if f.endswith(".npz")
        )
        if npzs:
            logger.info(f"Scanned {dataset_name} (.npz): {len(npzs)} valid patches")
            return npzs, npzs

    logger.error(f"Dataset patches not found for: {dataset_name} under {base_dir}")
    return [], []


def split_patches(
    image_paths: List[str],
    label_paths: List[str],
    val_ratio: float = 0.2,
    test_gt_paths: Optional[List[str]] = None,
) -> dict:
    """Deterministic split of explicit path lists into train/val/test."""
    n = len(image_paths)
    if n == 0:
        return {"train": ([], []), "val": ([], []), "test": ([], [])}

    keys = [f"WEB/{i:04d}" for i in range(n)]
    has_gt = test_gt_paths is not None and len(test_gt_paths) == n
    sp = make_split(
        keys,
        test_ratio=0.2 if (has_gt and n >= 5) else 0.0,
        val_ratio=val_ratio if n >= 2 else 0.0,
        split_seed=42,
    )
    idx_map = {k: i for i, k in enumerate(keys)}
    tr_idx = [idx_map[k] for k in sp["train"]]
    va_idx = [idx_map[k] for k in sp["val"]]
    te_idx = [idx_map[k] for k in sp["test"]]

    return {
        "train": ([image_paths[i] for i in tr_idx], [label_paths[i] for i in tr_idx]),
        "val": ([image_paths[i] for i in va_idx], [label_paths[i] for i in va_idx]),
        "test": (
            [image_paths[i] for i in te_idx],
            [(test_gt_paths[i] if has_gt else label_paths[i]) for i in te_idx],
        ),
    }
