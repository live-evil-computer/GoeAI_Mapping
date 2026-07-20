"""
伪标签更新模块 (LabelRefiner)

基于 AP-UDL 算法的置信度驱动伪标签更新:
  - 水稻 (class=1) 低置信 → 降级为不确定 (class=2)
  - 不确定 (class=2) 高置信 → 升级为水稻 (class=1)
  - 非水稻 (class=0) 高置信 → 升级为不确定 (class=2)
"""
import os
import logging
import rasterio
import numpy as np
import torch
import torch.nn as nn
from typing import List
from tqdm import tqdm

logger = logging.getLogger(__name__)


class LabelRefiner:
    """基于模型预测置信度更新伪标签

    参考 py_code.txt (LabelRefiner) 第 358-396 行
    """

    @staticmethod
    def update(
        model: nn.Module,
        image_paths: List[str],
        label_paths: List[str],
        save_dir: str,
        device: torch.device = None,
    ):
        """使用模型预测更新一批 patch 的伪标签

        Args:
            model: 训练中的 PyTorch 模型 (输出 logits, 取 index=1 为水稻概率)
            image_paths: image_*.tif 路径列表
            label_paths: label_*.tif 路径列表 (原伪标签)
            save_dir: 更新后标签的保存目录 ({name}_label_pseudo/)
            device: 计算设备
        """
        os.makedirs(save_dir, exist_ok=True)
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        model.eval()
        updated_count = 0

        with torch.no_grad():
            for img_path, lbl_path in tqdm(
                zip(image_paths, label_paths),
                total=len(image_paths),
                desc="Updating Labels",
                leave=False,
            ):
                try:
                    # 读取影像和原标签
                    with rasterio.open(img_path) as src:
                        image = src.read().astype(np.float32)
                    with rasterio.open(lbl_path) as src:
                        label = src.read(1).astype(np.uint8)

                    # 模型推理 → 水稻概率图
                    img_t = torch.from_numpy(image).unsqueeze(0).to(device)
                    logits = model(img_t)  # (1, 2, H, W)
                    prob_map = torch.sigmoid(logits).squeeze(0)[1].cpu().numpy()

                    # 应用标签更新规则
                    updated_label = label.copy()
                    flat_probs = prob_map.ravel()

                    # --- 规则 1: 水稻 (class=1) 低置信 → class=2 ---
                    mask1 = (label == 1)
                    if mask1.sum() > 0:
                        thr1 = np.percentile(flat_probs[mask1.ravel()], 7)
                        downgrade = mask1 & (prob_map <= thr1) & (prob_map < 0.2)
                        updated_label[downgrade] = 2

                    # --- 规则 2: 不确定 (class=2) 高置信 → class=1 或 class=0 ---
                    mask2 = (label == 2)
                    if mask2.sum() > 0:
                        hi_thr = np.percentile(flat_probs[mask2.ravel()], 93)
                        lo_thr = np.percentile(flat_probs[mask2.ravel()], 7)
                        upgrade_rice = mask2 & (prob_map >= hi_thr) & (prob_map > 0.8)
                        upgrade_bg = mask2 & (prob_map <= lo_thr) & (prob_map < 0.2)
                        updated_label[upgrade_rice] = 1
                        updated_label[upgrade_bg] = 0

                    # --- 规则 3: 非水稻 (class=0) 高置信 → class=2 ---
                    mask0 = (label == 0)
                    if mask0.sum() > 0:
                        hi_thr0 = np.percentile(flat_probs[mask0.ravel()], 93)
                        upgrade = mask0 & (prob_map >= hi_thr0) & (prob_map > 0.85)
                        updated_label[upgrade] = 2

                    # 保存更新后的标签 (与原始标签同名的 GeoTIFF)
                    profile = rasterio.open(lbl_path).profile
                    profile.update(count=1, dtype=rasterio.uint8)
                    out_path = os.path.join(save_dir, os.path.basename(lbl_path))
                    with rasterio.open(out_path, 'w', **profile) as dst:
                        dst.write(updated_label.astype(np.uint8), 1)

                    updated_count += 1

                except Exception as e:
                    logger.warning(f"LabelRefiner failed for {os.path.basename(img_path)}: {e}")
                    continue

        logger.info(f"LabelRefiner: {updated_count}/{len(image_paths)} patches updated → {save_dir}")


class LabelStats:
    """伪标签像素统计与 GT 评估工具"""

    @staticmethod
    def count_pixel_classes(label_paths: List[str]) -> tuple:
        """统计伪标签中 0/1/2 三类像素总数与占比"""
        cnt0 = cnt1 = cnt2 = 0
        for lbl_path in tqdm(label_paths, desc="Counting Pixels", leave=False):
            try:
                with rasterio.open(lbl_path) as src:
                    lbl = src.read(1)
                cnt0 += int((lbl == 0).sum())
                cnt1 += int((lbl == 1).sum())
                cnt2 += int((lbl == 2).sum())
            except Exception:
                continue
        total = cnt0 + cnt1 + cnt2
        return cnt0, cnt1, cnt2, total

    @staticmethod
    def compute_pseudo_vs_gt(pseudo_paths: List[str], gt_paths: List[str]) -> dict:
        """评估伪标签 vs Ground Truth (水稻 class=1 的指标)"""
        from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

        all_pred, all_true = [], []
        for p_path, g_path in tqdm(zip(pseudo_paths, gt_paths), desc="Pseudo vs GT", leave=False):
            try:
                with rasterio.open(p_path) as src:
                    pseudo = src.read(1)
                with rasterio.open(g_path) as src:
                    gt = src.read(1)
                mask = (gt != 255) & (pseudo != 2)
                if mask.sum() == 0:
                    continue
                all_pred.append(pseudo[mask])
                all_true.append(gt[mask])
            except Exception:
                continue

        if not all_pred:
            return {'oa': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

        y_pred = np.concatenate(all_pred)
        y_true = np.concatenate(all_true)

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        oa = (tp + tn) / (tp + tn + fp + fn + 1e-6)

        return {'oa': oa, 'precision': precision, 'recall': recall, 'f1': f1}
