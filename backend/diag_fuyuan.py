"""
对比诊断: 抚远2023 (训练分布) vs 抚远2024 (年份偏移)
训练代码 REGIONS=['US64','JPN64','FY64'], 所以 FY64_2023 属于训练分布。
若 2023 patch 也输出 0% 水稻, 说明问题不在泛化, 而在推理管线本身。
"""
import sys, os, numpy as np, torch, rasterio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model.config import InferenceConfig
from model.inference import load_model

PATCH_DIR = InferenceConfig.PATCH_DIR

# 两个对比 patch
patches = [
    ('FY2023 (训练分布)', 'patch_1938_691_2023.tif'),
    ('FY2024 (年份偏移)', 'patch_1945_700_2024.tif'),
]

print('=' * 70)
print('加载模型...')
model = load_model(device='cpu')
model.eval()
print('模型加载成功')
print('=' * 70)

for label, fname in patches:
    path = os.path.join(PATCH_DIR, fname)
    if not os.path.exists(path):
        print(f'\n[{label}] 文件不存在: {fname}')
        continue

    print(f'\n[{label}] {fname}')
    print('-' * 70)
    with rasterio.open(path) as src:
        data = src.read().astype(np.float32)
        bounds = src.bounds
        # 检查每个波段的统计 (前5个 + 后5个)
        print(f'  Shape: {data.shape}')
        print(f'  Bounds: {bounds}')
        print(f'  全局: range=[{data.min():.4f}, {data.max():.4f}], '
              f'mean={data.mean():.4f}, std={data.std():.4f}')
        print(f'  NaN: {np.isnan(data).sum()}, Inf: {np.isinf(data).sum()}')
        # 检查是否有 255 (训练时用 255 作 fill_value, 会筛除)
        n255 = (data == 255).sum()
        print(f'  像素==255 (训练fill_value): {n255}')

        # 前5/后5 波段统计
        print('  波段统计 (前5):')
        for i in range(5):
            print(f'    A{i:02d}: mean={data[i].mean():.4f}, '
                  f'std={data[i].std():.4f}, '
                  f'range=[{data[i].min():.4f}, {data[i].max():.4f}]')
        print('  波段统计 (后5):')
        for i in range(59, 64):
            print(f'    A{i:02d}: mean={data[i].mean():.4f}, '
                  f'std={data[i].std():.4f}, '
                  f'range=[{data[i].min():.4f}, {data[i].max():.4f}]')

    # 推理 (整patch一次, 256x256)
    tensor = torch.from_numpy(data).unsqueeze(0)
    with torch.no_grad():
        output = model(tensor)

    ch0 = output[0, 0].numpy()
    ch1 = output[0, 1].numpy()
    sig1 = 1 / (1 + np.exp(-ch1))
    diff = ch1 - ch0
    softmax_rice = 1 / (1 + np.exp(-diff))

    print(f'  模型输出 ch0 (bg): mean={ch0.mean():.4f}, '
          f'range=[{ch0.min():.4f}, {ch0.max():.4f}]')
    print(f'  模型输出 ch1 (rice): mean={ch1.mean():.4f}, '
          f'range=[{ch1.min():.4f}, {ch1.max():.4f}]')
    print(f'  sigmoid(ch1): mean={sig1.mean():.4f}, '
          f'range=[{sig1.min():.4f}, {sig1.max():.4f}]')
    print(f'    >0.5: {(sig1 > 0.5).sum()} 像素 ({(sig1 > 0.5).mean():.2%})')
    print(f'    >0.3: {(sig1 > 0.3).sum()} 像素 ({(sig1 > 0.3).mean():.2%})')
    print(f'    >0.2: {(sig1 > 0.2).sum()} 像素 ({(sig1 > 0.2).mean():.2%})')
    print(f'  softmax rice (sigmoid(ch1-ch0)): mean={softmax_rice.mean():.4f}, '
          f'range=[{softmax_rice.min():.4f}, {softmax_rice.max():.4f}]')
    print(f'    >0.5: {(softmax_rice > 0.5).sum()} 像素 '
          f'({(softmax_rice > 0.5).mean():.2%})')

    # 4x4 空间分布
    h, w = sig1.shape
    print('  sigmoid(ch1) 空间 4x4:')
    for r in range(4):
        vals = []
        for c in range(4):
            r0, r1 = r * h // 4, (r + 1) * h // 4
            c0, c1 = c * w // 4, (c + 1) * w // 4
            vals.append(f'{sig1[r0:r1, c0:c1].mean():.3f}')
        print('    ' + ' | '.join(vals))

print('\n' + '=' * 70)
print('诊断完成')
print('=' * 70)
