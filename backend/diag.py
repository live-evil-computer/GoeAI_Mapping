"""诊断脚本: 分析模型对三江平原 patch 的输出概率分布"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import rasterio
from model import load_model, InferenceConfig

patch_path = os.path.join('cache', 'patches', 'patch_1913_684_2024.tif')

with rasterio.open(patch_path) as src:
    image = src.read().astype(np.float32)

print(f"=== Input patch: {patch_path} ===")
print(f"Shape: {image.shape}, dtype: {image.dtype}")
print(f"Pixel stats: min={image.min():.4f} max={image.max():.4f} mean={image.mean():.4f} std={image.std():.4f}")
print(f"NaN count: {np.isnan(image).sum()}, fill(255) count: {(image==255).sum()}")

model = load_model()
model.eval()

with torch.no_grad():
    tensor = torch.from_numpy(image).unsqueeze(0).to(InferenceConfig.DEVICE)
    logits = model(tensor)

    print(f"\n=== Raw logits (shape {logits.shape}) ===")
    for ch, name in [(0, 'background'), (1, 'rice')]:
        l = logits[0, ch]
        print(f"  [{name}] min={l.min():.4f} max={l.max():.4f} mean={l.mean():.4f}")

    sig = torch.sigmoid(logits[0, 1]).cpu().numpy()
    sm = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()

    print(f"\n=== Sigmoid(rice logit) [CORRECT] ===")
    print(f"  min={sig.min():.4f} max={sig.max():.4f} mean={sig.mean():.4f} median={np.median(sig):.4f}")
    for p in [50, 75, 90, 95, 99]:
        print(f"  p{p}={np.percentile(sig, p):.4f}")
    for t in [0.1, 0.2, 0.3, 0.5, 0.7]:
        cnt = (sig > t).sum()
        print(f"  > {t}: {cnt}/{sig.size} ({cnt/sig.size*100:.1f}%)")

    print(f"\n=== Softmax(rice) [OLD/BUGGY] ===")
    print(f"  min={sm.min():.4f} max={sm.max():.4f} mean={sm.mean():.4f}")
    for t in [0.3, 0.5]:
        cnt = (sm > t).sum()
        print(f"  > {t}: {cnt}/{sm.size} ({cnt/sm.size*100:.1f}%)")

    print(f"\n=== Spatial distribution check (sigmoid, 4x4 grid mean) ===")
    h, w = sig.shape
    for r in range(4):
        row_vals = []
        for c in range(4):
            block = sig[r*h//4:(r+1)*h//4, c*w//4:(c+1)*w//4]
            row_vals.append(f"{block.mean():.2f}")
        print(f"  " + " ".join(row_vals))
