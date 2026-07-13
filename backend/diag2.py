"""
诊断脚本: 检查模型双通道输出和输入数据
用法: cd backend && ..\venv\Scripts\python.exe diag2.py
"""
import os
import sys
import numpy as np
import torch
import rasterio
from pathlib import Path

# 添加 backend 目录到 path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model.config import InferenceConfig
from model.unet import UNet
from model.inference import load_model


def load_cached_patch(patch_id=None):
    """加载一个缓存的 patch"""
    patch_dir = InferenceConfig.PATCH_DIR
    if not os.path.exists(patch_dir):
        print(f"ERROR: patch dir not found: {patch_dir}")
        sys.exit(1)

    tif_files = list(Path(patch_dir).glob("patch_*.tif"))
    if not tif_files:
        print(f"ERROR: no cached patches in {patch_dir}")
        sys.exit(1)

    if patch_id:
        target = Path(patch_dir) / f"patch_{patch_id}.tif"
        if target.exists():
            tif_files = [target]

    print(f"Found {len(tif_files)} cached patches:")
    for f in tif_files[:5]:
        print(f"  {f.name}")
    if len(tif_files) > 5:
        print(f"  ... and {len(tif_files) - 5} more")

    # 用第一个 patch
    patch_path = str(tif_files[0])
    print(f"\nLoading: {Path(patch_path).name}")
    with rasterio.open(patch_path) as src:
        data = src.read().astype(np.float32)
        bounds = src.bounds
        band_names = src.descriptions or [f"B{i}" for i in range(src.count)]

    return data, bounds, band_names, patch_path


def main():
    print("=" * 60)
    print("DIAGNOSTIC: Model output analysis")
    print("=" * 60)

    # 1. 加载缓存 patch
    data, bounds, band_names, patch_path = load_cached_patch()
    print(f"\n--- Input Data ---")
    print(f"Shape: {data.shape}")  # (64, 256, 256)
    print(f"Bounds: {bounds}")
    print(f"Band names (first 5): {band_names[:5]}")
    print(f"Band names (last 5): {band_names[-5:]}")
    print(f"Overall: min={data.min():.4f}, max={data.max():.4f}, mean={data.mean():.4f}, std={data.std():.4f}")

    # 检查每个波段的统计
    print(f"\n--- Per-band statistics (first 10 bands) ---")
    for i in range(min(10, data.shape[0])):
        b = data[i]
        print(f"  Band {i:02d}: min={b.min():.4f}, max={b.max():.4f}, mean={b.mean():.4f}, std={b.std():.4f}")

    # 2. 加载模型
    print(f"\n--- Loading Model ---")
    device = InferenceConfig.DEVICE
    print(f"Device: {device}")
    model = load_model(device=device)

    # 检查 state_dict keys
    state_dict = torch.load(InferenceConfig.MODEL_PATH, map_location=device)
    print(f"State dict keys: {len(state_dict)}")

    # 3. 运行推理
    print(f"\n--- Running Inference ---")
    tensor = torch.from_numpy(data).unsqueeze(0).to(device)  # (1, 64, 256, 256)
    print(f"Input tensor shape: {tensor.shape}")

    model.eval()
    with torch.no_grad():
        output = model(tensor)  # (1, 2, 256, 256)

    print(f"Output shape: {output.shape}")  # (1, 2, 256, 256)

    # 4. 分析双通道输出
    ch0 = output[0, 0].cpu().numpy()  # background logit
    ch1 = output[0, 1].cpu().numpy()  # rice logit

    print(f"\n--- Channel 0 (background logit) ---")
    print(f"  min={ch0.min():.4f}, max={ch0.max():.4f}, mean={ch0.mean():.4f}, std={ch0.std():.4f}")

    print(f"\n--- Channel 1 (rice logit) ---")
    print(f"  min={ch1.min():.4f}, max={ch1.max():.4f}, mean={ch1.mean():.4f}, std={ch1.std():.4f}")

    print(f"\n--- Logit difference (ch1 - ch0) ---")
    diff = ch1 - ch0
    print(f"  min={diff.min():.4f}, max={diff.max():.4f}, mean={diff.mean():.4f}, std={diff.std():.4f}")

    # 5. 概率计算
    sigmoid_ch1 = 1 / (1 + np.exp(-ch1))
    softmax_ch1 = np.exp(ch1) / (np.exp(ch0) + np.exp(ch1))

    print(f"\n--- Sigmoid(ch1) [correct per training] ---")
    print(f"  min={sigmoid_ch1.min():.4f}, max={sigmoid_ch1.max():.4f}, mean={sigmoid_ch1.mean():.4f}")
    print(f"  >0.5: {(sigmoid_ch1 > 0.5).sum()} pixels ({(sigmoid_ch1 > 0.5).mean():.2%})")
    print(f"  >0.3: {(sigmoid_ch1 > 0.3).sum()} pixels ({(sigmoid_ch1 > 0.3).mean():.2%})")
    print(f"  >0.1: {(sigmoid_ch1 > 0.1).sum()} pixels ({(sigmoid_ch1 > 0.1).mean():.2%})")

    print(f"\n--- Softmax(ch1) [used by py代码.txt run_inference] ---")
    print(f"  min={softmax_ch1.min():.4f}, max={softmax_ch1.max():.4f}, mean={softmax_ch1.mean():.4f}")
    print(f"  >0.5: {(softmax_ch1 > 0.5).sum()} pixels ({(softmax_ch1 > 0.5).mean():.2%})")
    print(f"  >0.3: {(softmax_ch1 > 0.3).sum()} pixels ({(softmax_ch1 > 0.3).mean():.2%})")

    # 6. 空间分布 (4x4 网格)
    print(f"\n--- Spatial distribution (4x4 grid, sigmoid(ch1) mean) ---")
    h, w = sigmoid_ch1.shape
    for r in range(4):
        row_vals = []
        for c in range(4):
            r0, r1 = r * h // 4, (r + 1) * h // 4
            c0, c1 = c * w // 4, (c + 1) * w // 4
            row_vals.append(f"{sigmoid_ch1[r0:r1, c0:c1].mean():.3f}")
        print(f"  Row {r}: {' | '.join(row_vals)}")

    # 7. Sigmoid(ch0) - background probability
    sigmoid_ch0 = 1 / (1 + np.exp(-ch0))
    print(f"\n--- Sigmoid(ch0) [background prob] ---")
    print(f"  min={sigmoid_ch0.min():.4f}, max={sigmoid_ch0.max():.4f}, mean={sigmoid_ch0.mean():.4f}")
    print(f"  >0.5: {(sigmoid_ch0 > 0.5).sum()} pixels ({(sigmoid_ch0 > 0.5).mean():.2%})")

    # 8. 检查 BatchNorm 状态
    print(f"\n--- BatchNorm running stats check ---")
    bn_count = 0
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            bn_count += 1
            if bn_count <= 3:  # 只打印前3个
                print(f"  {name}: running_mean={module.running_mean.mean():.4f}, running_var={module.running_var.mean():.4f}")
    print(f"  Total BatchNorm layers: {bn_count}")

    # 9. 检查输入数据值域是否与训练一致
    print(f"\n--- Input data range check ---")
    print(f"  Data range: [{data.min():.4f}, {data.max():.4f}]")
    print(f"  Expected: embedding values typically in [-0.5, 0.5]")
    print(f"  # NaN: {np.isnan(data).sum()}")
    print(f"  # Inf: {np.isinf(data).sum()}")
    print(f"  # zeros: {(data == 0).sum()} ({(data == 0).mean():.2%})")

    print("\n" + "=" * 60)
    print("Diagnostic complete")
    print("=" * 60)


if __name__ == "__main__":
    main()
