"""
下载加州萨克拉门托谷地 patch 并测试模型。
"""
import sys, os, numpy as np, rasterio, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()
# 如需代理，取消注释并填入代理地址
# os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7890'
# os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'
# os.environ['NO_PROXY'] = 'localhost,127.0.0.1'

import ee
from model.config import InferenceConfig
from model.inference import load_model
from services.gee_service import download_patch
from services.cache_service import PatchGrid, PatchCache

service_account = os.environ.get('SERVICE_ACCOUNT_EMAIL')
key_file = os.environ.get('SERVICE_ACCOUNT_KEY')
credentials = ee.ServiceAccountCredentials(service_account, key_file)
ee.Initialize(credentials)
print('GEE initialized')

# 加州萨克拉门托谷地水稻区
# Colusa 附近 ~-122.0, 39.2; Marysville ~-121.6, 39.1
test_centers = [
    ('Colusa-CA-1', -122.0, 39.2),
    ('Colusa-CA-2', -121.8, 39.3),
    ('Marysville-CA', -121.6, 39.1),
]

print('\n加载模型...')
model = load_model(device='cpu')
model.eval()

cache = PatchCache()

for name, lon, lat in test_centers:
    print(f'\n{"=" * 60}')
    print(f'下载 {name}: ({lon}, {lat})')
    print('=' * 60)

    try:
        # 用 PatchGrid 生成 patch (256x256, ~7km)
        patches = PatchGrid.get_roi_patches(
            west=lon - 0.01, south=lat - 0.01,
            east=lon + 0.01, north=lat + 0.01,
            year=2024
        )
        patch = patches[0]
        print(f'Patch: col={patch.col}, row={patch.row}, '
              f'bounds=({patch.west:.4f}, {patch.south:.4f}, '
              f'{patch.east:.4f}, {patch.north:.4f})')

        # 检查是否已缓存
        cached, missing = cache.check_patches([patch])
        if cached:
            patch = cached[0]
            print(f'已缓存: {os.path.basename(patch.file_path)}')
        else:
            print('下载中...')
            arr = download_patch(patch)
            cache.save_patch(patch, arr)
            print(f'下载完成: {os.path.basename(patch.file_path)}')

        # 读取并推理
        arr = cache.load_patch(patch)
        print(f'数据形状: {arr.shape}, range=[{arr.min():.4f}, {arr.max():.4f}], '
              f'mean={arr.mean():.4f}, std={arr.std():.4f}')

        tensor = torch.from_numpy(arr).unsqueeze(0)
        with torch.no_grad():
            output = model(tensor)

        ch1 = output[0, 1].numpy()
        sig = 1 / (1 + np.exp(-ch1))

        print(f'sigmoid(ch1): mean={sig.mean():.4f}, '
              f'range=[{sig.min():.4f}, {sig.max():.4f}]')
        print(f'  >0.5: {(sig > 0.5).sum()} 像素 ({(sig > 0.5).mean():.2%})')
        print(f'  >0.3: {(sig > 0.3).sum()} 像素 ({(sig > 0.3).mean():.2%})')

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

    except Exception as e:
        print(f'失败: {e}')
        import traceback
        traceback.print_exc()

print('\n诊断完成')
