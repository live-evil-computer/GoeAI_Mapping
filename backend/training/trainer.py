"""
AP-UDL 多轮自训练引擎

完全对齐 py_code.txt 的训练流程:
  - Round 1: TriMask 原始伪标签训练 (class=2 不计 loss)
  - LabelRefiner: 逐轮更新伪标签
  - Round 2+: 更新后的伪标签训练

支持两种模式:
  - scratch: 从头训练 (每次创建新模型)
  - finetune: 加载已有模型权重继续微调
"""
import os
import gc
import json
import time
import logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple, Callable
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ==================== 模型定义 (与 py_code.txt 一致) ====================

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.double_conv(x)


class UNetTrain(nn.Module):
    """训练用 UNet (与 py_code.txt 架构完全一致)"""
    def __init__(self, in_channels=64, num_classes=2):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = DoubleConv(256, 512)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(512, 1024)
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = DoubleConv(1024, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = DoubleConv(128, 64)
        self.out_conv = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out_conv(d1)


# ==================== 训练器 ====================

class Trainer:
    """单轮训练器

    Args:
        model: PyTorch 模型
        train_loader: 训练 DataLoader
        val_loader: 验证 DataLoader
        lr: 学习率
        device: 计算设备
    """
    def __init__(
        self, model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        lr: float = 1e-4,
        device: torch.device = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.criterion = nn.BCEWithLogitsLoss(reduction='none')
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def train_epoch(self, epoch: int) -> float:
        """训练一个 epoch，返回平均 loss"""
        self.model.train()
        epoch_loss = 0.0
        pbar = tqdm(self.train_loader, desc=f'Train Ep {epoch}', leave=False)
        for imgs, lbls in pbar:
            imgs, lbls = imgs.to(self.device), lbls.to(self.device)
            preds = self.model(imgs)[:, 1, :, :]  # 取水稻通道

            # --- 损失计算 (与 py_code.txt 一致) ---
            valid_mask = (lbls != 2).float()           # 忽略 class=2
            binary_lbls = (lbls == 1).float()           # 二值化: 1=水稻, 0=非水稻
            weights = torch.where(binary_lbls == 1, 1.0, 0.3)  # 正样本加权

            loss = (self.criterion(preds, binary_lbls) * weights * valid_mask).sum() \
                   / (valid_mask.sum() + 1e-6)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            epoch_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        return epoch_loss / len(self.train_loader)

    def validate(self) -> Tuple[float, float, float]:
        """验证集评估，返回 (precision, recall, f1)"""
        from sklearn.metrics import precision_score, recall_score, f1_score

        self.model.eval()
        preds_all, labels_all = [], []

        with torch.no_grad():
            for imgs, lbls in self.val_loader:
                imgs, lbls = imgs.to(self.device), lbls.to(self.device)
                outputs = self.model(imgs)
                probs = torch.sigmoid(outputs[:, 1, :, :])
                preds = (probs > 0.5).long()

                mask = (lbls != 2)
                if mask.sum() > 0:
                    preds_all.append(preds[mask].cpu().numpy())
                    labels_all.append(lbls[mask].cpu().numpy())

        if not preds_all:
            return 0.0, 0.0, 0.0

        y_pred = np.concatenate(preds_all)
        y_true = np.concatenate(labels_all)

        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        return precision, recall, f1

    def run(self, epochs: int, save_path: str,
            progress_callback: Callable = None) -> Dict:
        """运行完整训练

        Args:
            epochs: 训练轮数
            save_path: 模型权重保存路径
            progress_callback: fn(epoch, total_epochs, metrics_dict)

        Returns:
            dict: {best_val_f1, save_path, ...}
        """
        logger.info(f"Training started: {epochs} epochs, save to {save_path}")
        print(f"{'Epoch':<6} | {'Train Loss':<10} | {'Val P':<8} | {'Val R':<8} | {'Val F1':<8}")
        print("-" * 55)

        best_f1 = 0.0
        metrics_log = []

        for epoch in range(1, epochs + 1):
            loss = self.train_epoch(epoch)
            val_p, val_r, val_f1 = self.validate()

            print(f"{epoch:<6} | {loss:.4f}     | {val_p:.4f}   | {val_r:.4f}   | {val_f1:.4f}")

            metrics_log.append({
                'epoch': epoch, 'loss': float(loss),
                'val_precision': float(val_p), 'val_recall': float(val_r), 'val_f1': float(val_f1),
            })

            if val_f1 > best_f1:
                best_f1 = val_f1
                torch.save(self.model.state_dict(), save_path)
                logger.info(f"  → Best model saved (F1={best_f1:.4f})")

            if progress_callback:
                progress_callback(epoch, epochs, {
                    'loss': loss, 'val_f1': val_f1, 'best_f1': best_f1
                })

        # 如果一直没有保存过, 最终保存一次
        if not os.path.exists(save_path):
            torch.save(self.model.state_dict(), save_path)

        result = {
            'best_val_f1': best_f1,
            'save_path': save_path,
            'epochs_completed': epochs,
            'metrics': metrics_log,
        }
        logger.info(f"Training done: best_f1={best_f1:.4f}")
        return result


# ==================== AP-UDL 主流程 ====================

def run_apudl_pipeline(
    train_img_paths: List[str],
    train_lbl_paths: List[str],
    val_img_paths: List[str],
    val_lbl_paths: List[str],
    test_img_paths: List[str],
    test_gt_paths: List[str],
    dataset_name: str,
    training_base_dir: str,
    weights_dir: str,
    arch: str = 'unet',
    mode: str = 'scratch',
    base_weight: Optional[str] = None,
    rounds: int = 7,
    epochs_per_round: int = 13,
    batch_size: int = 15,
    lr: float = 1e-4,
    device: torch.device = None,
    progress_callback: Callable = None,
) -> Dict:
    """AP-UDL 多轮自训练主流程

    流程 (与 py_code.txt run_pipeline 一致):
        Round 1: 用原始 TriMask 伪标签训练 → LabelRefiner 更新标签
        Round 2-7: 用更新后的标签训练 → LabelRefiner 更新标签
        最终: 在 GT 上评估

    Args:
        train_img_paths: 训练集影像路径
        train_lbl_paths: 训练集标签路径 (原始伪标签)
        val_img_paths: 验证集影像路径
        val_lbl_paths: 验证集标签路径
        test_img_paths: 测试集影像路径 (如有 GT)
        test_gt_paths: 测试集 GT 路径
        dataset_name: 数据集名 (用于目录定位)
        training_base_dir: training_data/ 目录
        weights_dir: 权重保存目录
        arch: 模型架构 ('unet' | 其他)
        mode: 'scratch' (从头) | 'finetune' (微调)
        base_weight: fine-tune 模式的基础权重路径
        rounds: AP-UDL 轮数
        epochs_per_round: 每轮 epoch 数
        batch_size: batch size
        lr: learning rate
        device: 计算设备
        progress_callback: fn(current, total, message)

    Returns:
        dict: 训练结果 {rounds, best_f1, model_path, ...}
    """
    from training.dataset import create_dataloaders, TrainingPatchDataset
    from training.label_refiner import LabelRefiner, LabelStats

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    logger.info(f"AP-UDL pipeline: arch={arch}, mode={mode}, rounds={rounds}, "
                f"epochs={epochs_per_round}, batch={batch_size}, lr={lr}")
    logger.info(f"Data: train={len(train_img_paths)}, val={len(val_img_paths)}, "
                f"test={len(test_img_paths)}")

    # 测试集 DataLoader (GT)
    test_loader = None
    if len(test_img_paths) > 0 and len(test_gt_paths) > 0:
        test_dataset = TrainingPatchDataset(test_img_paths, test_gt_paths)
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False
        )

    # 训练集 + 验证集的总标签路径 (用于 LabelRefiner)
    all_train_val_img = train_img_paths + val_img_paths
    all_train_val_lbl = train_lbl_paths + val_lbl_paths

    # 用于 round 1 的标签路径副本
    current_train_lbl = train_lbl_paths[:]
    current_val_lbl = val_lbl_paths[:]

    best_model_path = None
    round_results = []

    for round_idx in range(1, rounds + 1):
        if progress_callback:
            progress_callback(round_idx, rounds,
                              f'Round {round_idx}/{rounds} 开始训练...')

        logger.info(f"\n{'='*20} Round {round_idx} / {rounds} {'='*20}")

        # --- 标签统计 ---
        pseudo_ver = 'original' if round_idx == 1 else 'pseudo'
        all_pseudo_paths = current_train_lbl + current_val_lbl
        cnt0, cnt1, cnt2, total = LabelStats.count_pixel_classes(all_pseudo_paths)
        logger.info(f"Round {round_idx} labels: class0={cnt0}, class1={cnt1}, "
                    f"class2={cnt2}, total={total}")

        # --- 创建 DataLoader ---
        train_loader = create_dataloaders(
            train_img_paths, current_train_lbl,
            batch_size=batch_size, shuffle=True
        )
        val_loader = create_dataloaders(
            val_img_paths, current_val_lbl,
            batch_size=batch_size, shuffle=False
        )

        # --- 创建/加载模型 ---
        model = UNetTrain(in_channels=64, num_classes=2)
        if mode == 'finetune' and base_weight and os.path.exists(base_weight):
            try:
                state_dict = torch.load(base_weight, map_location=device)
                model.load_state_dict(state_dict, strict=False)
                logger.info(f"Loaded base weight: {base_weight}")
            except Exception as e:
                logger.warning(f"Failed to load base weight: {e}, starting from scratch")

        model = model.to(device)

        # --- 训练 ---
        trainer = Trainer(model, train_loader, val_loader, lr=lr, device=device)
        save_path = os.path.join(weights_dir, f"unet64_round{round_idx}.pth")

        def _train_progress(epoch, total_epochs, metrics):
            if progress_callback:
                progress_callback(
                    round_idx, rounds,
                    f'Round {round_idx} 训练中: Epoch {epoch}/{total_epochs}, '
                    f'Loss={metrics["loss"]:.4f}, F1={metrics["val_f1"]:.4f}'
                )

        trainer.run(epochs=epochs_per_round, save_path=save_path,
                    progress_callback=_train_progress)
        best_model_path = save_path

        # --- 更新伪标签 (除最后一轮外) ---
        if round_idx < rounds:
            if progress_callback:
                progress_callback(round_idx, rounds,
                                  f'Round {round_idx} 更新伪标签...')

            logger.info("Updating pseudo-labels with LabelRefiner...")
            pseudo_dir = os.path.join(
                training_base_dir, f'{dataset_name}_label_pseudo'
            )

            # 只更新训练集和验证集的标签
            LabelRefiner.update(
                model, all_train_val_img, all_train_val_lbl,
                pseudo_dir, device=device
            )

            # 后续轮次使用更新后的标签
            pseudo_lbl_dir = pseudo_dir
            current_train_lbl = [
                os.path.join(pseudo_lbl_dir, os.path.basename(p))
                for p in train_lbl_paths
            ]
            current_val_lbl = [
                os.path.join(pseudo_lbl_dir, os.path.basename(p))
                for p in val_lbl_paths
            ]

        # --- 清理 CUDA 缓存 ---
        del model, trainer, train_loader, val_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        round_results.append({
            'round': round_idx,
            'pseudo_version': pseudo_ver,
            'label_stats': {'class_0': cnt0, 'class_1': cnt1, 'class_2': cnt2, 'total': total},
            'model_path': save_path,
        })

    # --- 最终 GT 评估 ---
    final_metrics = {'precision': 0, 'recall': 0, 'f1': 0, 'ioa': 0}
    if test_loader is not None and os.path.exists(best_model_path):
        if progress_callback:
            progress_callback(rounds, rounds, '最终 GT 评估...')

        logger.info("Performing final evaluation on Ground Truth...")
        final_metrics = _evaluate_on_gt(best_model_path, test_loader, device)

    result = {
        'status': 'completed',
        'arch': arch,
        'mode': mode,
        'rounds': rounds,
        'epochs_per_round': epochs_per_round,
        'batch_size': batch_size,
        'lr': lr,
        'num_patches': len(train_img_paths) + len(val_img_paths),
        'best_model_path': best_model_path,
        'final_metrics': final_metrics,
        'round_results': round_results,
        'device': str(device),
    }

    logger.info(f"AP-UDL pipeline completed: {json.dumps(final_metrics, indent=2)}")
    return result


def _evaluate_on_gt(model_path: str, test_loader: DataLoader,
                    device: torch.device) -> Dict:
    """在 GT 测试集上做最终评估 (与 py_code.txt FinalTester 一致)"""
    from sklearn.metrics import confusion_matrix

    model = UNetTrain(in_channels=64, num_classes=2).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    all_preds, all_gts = [], []

    with torch.no_grad():
        for imgs, gts in tqdm(test_loader, desc="Testing on GT"):
            imgs, gts = imgs.to(device), gts.to(device)
            probs = torch.sigmoid(model(imgs)[:, 1, :, :])
            preds = (probs > 0.5).long()

            valid_mask = (gts != 255)
            if valid_mask.sum() > 0:
                all_preds.append(preds[valid_mask].cpu().numpy())
                all_gts.append(gts[valid_mask].cpu().numpy())

    if not all_gts:
        logger.warning("No valid GT pixels found for final evaluation")
        return {'precision': 0, 'recall': 0, 'f1': 0, 'ioa': 0, 'oa': 0}

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_gts)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    ioa = tp / (tp + fp + fn + 1e-6)
    oa = (tp + tn) / (tp + tn + fp + fn + 1e-6)

    metrics = {
        'precision': round(float(precision), 4),
        'recall': round(float(recall), 4),
        'f1': round(float(f1), 4),
        'ioa': round(float(ioa), 4),
        'oa': round(float(oa), 4),
    }
    logger.info(f"Final GT metrics: {json.dumps(metrics)}")
    return metrics
