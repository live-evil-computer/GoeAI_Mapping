"""
综合诊断: 验证模型是否能区分不同输入, 并测试所有缓存patch。
若模型对真实数据/零/随机噪声输出相同, 则模型损坏。
若模型能区分但所有patch都低概率, 则patch可能无水稻, 或数据管线有偏移。
"""
import sys, os, glob, numpy as np, torch, rasterio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model.config import InferenceConfig
from model.inference import load_model

PATCH_DIR = InferenceConfig.PATCH_DIR

print('=' * 70)
print('加载模型...')
model = load_model(device='cpu')
model.eval()

# 检查模型参数
n_params = sum(p.numel() for p in model.parameters())
print(f'模型参数总数: {n_params:,}')
print(f'模型训练模式: {model.training}')

# 检查BatchNorm running stats
print('\nBatchNorm running stats (前3层):')
bn_count = 0
for name, m in model.named_modules():
    if isinstance(m, torch.nn.BatchNorm2d) and bn_count < 3:
        rm = m.running_mean
        rv = m.running_var
        print(f'  {name}: running_mean range=[{rm.min():.4f}, {rm.max():.4f}], '
              f'running_var range=[{rv.min():.4f}, {rv.max():.4f}]')
        bn_count += 1

print('\n' + '=' * 70)
print('测试1: 模型对不同输入的响应')
print('=' * 70)

# 生成测试输入
np.random.seed(42)
real_patch = os.path.join(PATCH_DIR, 'patch_1945_700_2024.tif')
with rasterio.open(real_patch) as src:
    real_data = src.read().astype(np.float32)

inputs = {
    '真实数据 (FY2024)': real_data,
    '全零输入': np.zeros_like(real_data),
    '随机噪声 (N(0,0.125))': np.random.randn(*real_data.shape).astype(np.float32) * 0.125,
    '随机噪声 (N(0,1))': np.random.randn(*real_data.shape).astype(np.float32),
    '波段打乱 (反转)': real_data[::-1].copy(),
    '常数0.1': np.full_like(real_data, 0.1),
}

print(f'{"输入类型":<30} | {"ch1 mean":>10} | {"sig mean":>10} | '
      f'{"sig max":>10} | {"sig>0.5":>8}')
print('-' * 80)

for label, data in inputs.items():
    tensor = torch.from_numpy(data).unsqueeze(0)
    with torch.no_grad():
        output = model(tensor)
    ch1 = output[0, 1].numpy()
    sig = 1 / (1 + np.exp(-ch1))
    n_above = (sig > 0.5).sum()
    print(f'{label:<30} | {ch1.mean():>10.4f} | {sig.mean():>10.4f} | '
          f'{sig.max():>10.4f} | {n_above:>8}')

print('\n' + '=' * 70)
print('测试2: 所有缓存patch的预测结果')
print('=' * 70)

patch_files = sorted(glob.glob(os.path.join(PATCH_DIR, 'patch_*.tif')))
print(f'共 {len(patch_files)} 个缓存patch\n')

print(f'{"文件名":<35} | {"sig mean":>10} | {"sig max":>10} | '
      f'{"sig>0.5":>8} | {"sig>0.3":>8} | {"sig>0.2":>8}')
print('-' * 100)

best_patch = None
best_max = 0

for pf in patch_files:
    fname = os.path.basename(pf)
    with rasterio.open(pf) as src:
        data = src.read().astype(np.float32)

    tensor = torch.from_numpy(data).unsqueeze(0)
    with torch.no_grad():
        output = model(tensor)
    ch1 = output[0, 1].numpy()
    sig = 1 / (1 + np.exp(-ch1))

    n05 = (sig > 0.5).sum()
    n03 = (sig > 0.3).sum()
    n02 = (sig > 0.2).sum()

    print(f'{fname:<35} | {sig.mean():>10.4f} | {sig.max():>10.4f} | '
          f'{n05:>8} | {n03:>8} | {n02:>8}')

    if sig.max() > best_max:
        best_max = sig.max()
        best_patch = fname

print(f'\n最高概率patch: {best_patch} (max sig = {best_max:.4f})')

# 对最佳patch做详细空间分析
if best_patch:
    print(f'\n--- 最佳patch详细分析: {best_patch} ---')
    with rasterio.open(os.path.join(PATCH_DIR, best_patch)) as src:
        data = src.read().astype(np.float32)
        bounds = src.bounds
    print(f'Bounds: {bounds}')

    tensor = torch.from_numpy(data).unsqueeze(0)
    with torch.no_grad():
        output = model(tensor)
    ch0 = output[0, 0].numpy()
    ch1 = output[0, 1].numpy()
    sig = 1 / (1 + np.exp(-ch1))

    # 8x8 空间分布
    h, w = sig.shape
    print('sigmoid(ch1) 空间 8x8:')
    for r in range(8):
        vals = []
        for c in range(8):
            r0, r1 = r * h // 8, (r + 1) * h // 8
            c0, c1 = c * w // 8, (c + 1) * w // 8
            vals.append(f'{sig[r0:r1, c0:c1].mean():.3f}')
        print('  ' + ' '.join(vals))

    # 最高概率区域
    flat_idx = np.argsort(sig.ravel())[-10:][::-1]
    print('最高概率的10个像素:')
    for idx in flat_idx:
        r, c = idx // w, idx % w
        print(f'  ({r},{c}): sig={sig[r,c]:.4f}, ch0={ch0[r,c]:.4f}, ch1={ch1[r,c]:.4f}')

print('\n' + '=' * 70)
print('诊断完成')
print('=' * 70)
