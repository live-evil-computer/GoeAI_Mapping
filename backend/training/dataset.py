"""
训练数据集加载模块
从 GeoTIFF patch 目录加载影像和标签，用于 PyTorch 训练
"""
import os
import logging
import rasterio
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

PATCH_SIZE = 256
IN_CHANNELS = 64


class TrainingPatchDataset(Dataset):
    """加载 image_*.tif / label_*.tif 配对的训练数据集

    Args:
        image_paths: 影像 GeoTIFF 路径列表, shape=(C,256,256)
        label_paths: 标签 GeoTIFF 路径列表, shape=(256,256), dtype=uint8
        augment: 是否启用数据增强 (TODO: 后续实现)
    """
    def __init__(self, image_paths: List[str], label_paths: List[str],
                 augment: bool = False):
        assert len(image_paths) == len(label_paths), \
            f"image/label count mismatch: {len(image_paths)} vs {len(label_paths)}"
        self.image_paths = image_paths
        self.label_paths = label_paths
        self.augment = augment

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        try:
            with rasterio.open(self.image_paths[idx]) as src:
                image = src.read().astype(np.float32)  # (C, H, W)
            with rasterio.open(self.label_paths[idx]) as src:
                label = src.read(1).astype(np.uint8)   # (H, W)
        except Exception as e:
            logger.warning(f"Failed to read patch [{idx}]: {e}, returning zeros")
            h, w = PATCH_SIZE, PATCH_SIZE
            image = np.zeros((IN_CHANNELS, h, w), dtype=np.float32)
            label = np.zeros((h, w), dtype=np.uint8)

        return torch.from_numpy(image), torch.from_numpy(label).long()


# ==================== 工具函数 ====================

def scan_dataset_patches(
    dataset_name: str,
    base_dir: str,
    pseudo_version: str = 'original',
) -> Tuple[List[str], List[str]]:
    """扫描训练数据集的 image/label 目录，返回匹配的 patch 路径列表

    Args:
        dataset_name: 数据集名称 (如 'CA64')
        base_dir: 训练数据根目录 (training_data/)
        pseudo_version: 'original' → 使用 _label_patches, 'pseudo' → 使用 _label_pseudo

    Returns:
        (image_paths, label_paths) 两个长度相同的列表
    """
    img_dir = os.path.join(base_dir, f'{dataset_name}_image_patches')
    lbl_dir = os.path.join(base_dir, f'{dataset_name}_label_patches')

    if pseudo_version == 'pseudo':
        pseudo_dir = os.path.join(base_dir, f'{dataset_name}_label_pseudo')
        if os.path.exists(pseudo_dir):
            lbl_dir = pseudo_dir
            logger.info(f"Using refined pseudo-labels from {pseudo_dir}")

    if not os.path.exists(img_dir):
        logger.error(f"Image directory not found: {img_dir}")
        return [], []

    # 扫描所有 image_*.tif, 匹配对应的 label_*.tif
    image_files = sorted([f for f in os.listdir(img_dir)
                          if f.startswith('image_') and f.endswith('.tif')])

    img_paths, lbl_paths = [], []
    for f in image_files:
        fid = f.split('_')[1].split('.')[0]  # "image_0000.tif" → "0000"
        lbl_f = f'label_{fid}.tif'
        img_path = os.path.join(img_dir, f)
        lbl_path = os.path.join(lbl_dir, lbl_f)
        if os.path.exists(img_path) and os.path.exists(lbl_path):
            img_paths.append(img_path)
            lbl_paths.append(lbl_path)

    logger.info(f"Scanned {dataset_name}: {len(img_paths)} valid patches "
                f"(pseudo_version={pseudo_version})")
    return img_paths, lbl_paths


def split_patches(
    image_paths: List[str],
    label_paths: List[str],
    val_ratio: float = 0.2,
    test_gt_paths: Optional[List[str]] = None,
) -> dict:
    """将 patch 列表划分为 train/val/(test) 三集

    Args:
        image_paths: 所有影像路径
        label_paths: 所有标签路径
        val_ratio: 验证集比例 (样本太少时会自动调整为 0)
        test_gt_paths: 如有 GT，则从训练集中等量抽取用于测试

    Returns:
        dict: { 'train': (img, lbl), 'val': (img, lbl), 'test': (img, lbl_or_gt) }
    """
    from sklearn.model_selection import train_test_split

    n = len(image_paths)
    if n == 0:
        return {'train': ([], []), 'val': ([], []), 'test': ([], [])}

    # 样本太少时不做验证集划分
    adjusted_val = 0.0 if n <= 1 else val_ratio

    indices = list(range(n))

    if test_gt_paths is not None and len(test_gt_paths) > 0:
        train_idx, val_idx = train_test_split(
            indices, test_size=adjusted_val, random_state=42
        )
        test_img = [image_paths[i] for i in train_idx[:len(test_gt_paths)]]
        test_lbl = [test_gt_paths[i] for i in range(min(len(test_gt_paths), len(train_idx)))]
        train_img = [image_paths[i] for i in train_idx[len(test_lbl):]]
        train_lbl = [label_paths[i] for i in train_idx[len(test_lbl):]]
        val_img = [image_paths[i] for i in val_idx]
        val_lbl = [label_paths[i] for i in val_idx]
    else:
        if adjusted_val > 0 and len(indices) > 1:
            train_idx, val_idx = train_test_split(
                indices, test_size=adjusted_val, random_state=42
            )
        else:
            train_idx, val_idx = indices, []
        train_img = [image_paths[i] for i in train_idx]
        train_lbl = [label_paths[i] for i in train_idx]
        val_img = [image_paths[i] for i in val_idx] if val_idx else []
        val_lbl = [label_paths[i] for i in val_idx] if val_idx else []
        test_img, test_lbl = [], []

    logger.info(f"Split: train={len(train_img)}, val={len(val_img)}, test={len(test_img)}")
    return {
        'train': (train_img, train_lbl),
        'val': (val_img, val_lbl),
        'test': (test_img, test_lbl),
    }


def create_dataloaders(
    image_paths: List[str],
    label_paths: List[str],
    batch_size: int = 15,
    shuffle: bool = True,
    augment: bool = False,
) -> DataLoader:
    """创建 DataLoader"""
    dataset = TrainingPatchDataset(image_paths, label_paths, augment=augment)
    return DataLoader(
        dataset, batch_size=batch_size,
        shuffle=shuffle, num_workers=0,  # Windows 下 num_workers=0 更稳定
        pin_memory=False,
    )
