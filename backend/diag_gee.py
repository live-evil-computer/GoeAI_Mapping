"""
验证数据管线: 对比 computePixels 与 GEE getInfo/sample 的像素值。
检查缓存TIF的波段元数据, 验证波段顺序是否正确。
"""
import sys, os, io, numpy as np, rasterio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 加载 .env
from dotenv import load_dotenv
load_dotenv()

# 设置代理 (如需代理，取消注释并填入代理地址)
# os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7890'
# os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'
# os.environ['NO_PROXY'] = 'localhost,127.0.0.1'

import ee
from model.config import InferenceConfig

# GEE初始化
service_account = os.environ.get('SERVICE_ACCOUNT_EMAIL')
key_file = os.environ.get('SERVICE_ACCOUNT_KEY')
if service_account and key_file:
    credentials = ee.ServiceAccountCredentials(service_account, key_file)
    ee.Initialize(credentials)
    print(f'GEE initialized: {service_account}')
else:
    ee.Initialize()
    print('GEE initialized (local)')

PATCH_DIR = InferenceConfig.PATCH_DIR
band_names = InferenceConfig.BAND_NAMES

# 1. 检查缓存TIF的波段元数据
print('\n' + '=' * 70)
print('1. 检查缓存TIF波段元数据')
print('=' * 70)
tif_path = os.path.join(PATCH_DIR, 'patch_1945_700_2024.tif')
with rasterio.open(tif_path) as src:
    print(f'文件: {os.path.basename(tif_path)}')
    print(f'  形状: {src.read().shape}')
    print(f'  CRS: {src.crs}')
    print(f'  dtype: {src.dtypes[0]}')
    print(f'  波段数: {src.count}')
    print(f'  描述: {src.descriptions}')
    print(f'  units: {src.units}')
    print(f'  bounds: {src.bounds}')
    # 读前5波段统计
    data = src.read().astype(np.float32)
    print('  前5波段:')
    for i in range(5):
        print(f'    Band {i+1}: mean={data[i].mean():.4f}, '
              f'std={data[i].std():.4f}')

# 2. 用 getInfo 获取同一个像素的值进行对比
print('\n' + '=' * 70)
print('2. 用 GEE getInfo 对比单像素值')
print('=' * 70)

# 缓存patch的左上角坐标
with rasterio.open(tif_path) as src:
    bounds = src.bounds
    west, north = bounds.left, bounds.top
    pixel_deg = InferenceConfig.PATCH_PIXEL_DEG

print(f'测试像素位置: ({west}, {north})')
print(f'像素大小: {pixel_deg}° ({pixel_deg*111320:.1f}m)')

# 方法A: computePixels (我们的方法)
year = 2024
collection = ee.ImageCollection(InferenceConfig.EMBEDDING_COLLECTION)
embedding = (collection
             .filterDate(f'{year}-01-01', f'{year}-12-31')
             .mosaic()
             .select(band_names))

grid = {
    'affineTransform': {
        'scaleX': pixel_deg,
        'translateX': west,
        'scaleY': -pixel_deg,
        'translateY': north,
        'shearX': 0, 'shearY': 0
    },
    'dimensions': {'width': 1, 'height': 1},
    'crsCode': 'EPSG:4326'
}

pixel_data = ee.data.computePixels({
    'expression': embedding,
    'fileFormat': 'NPY',
    'grid': grid,
    'bandIds': band_names
})

arr_compute = np.load(io.BytesIO(pixel_data))
print(f'\ncomputePixels 返回类型: dtype={arr_compute.dtype}')
if arr_compute.dtype.names is not None:
    print(f'  字段名: {arr_compute.dtype.names}')
    compute_values = {name: float(arr_compute[name].flat[0]) for name in band_names}
else:
    compute_values = {band_names[i]: float(arr_compute.flat[i]) for i in range(len(band_names))}

print(f'  前5波段值 (computePixels):')
for i in range(5):
    name = band_names[i]
    print(f'    {name}: {compute_values[name]:.6f}')

# 方法B: 缓存TIF的对应像素值
print(f'\n  前5波段值 (缓存TIF):')
for i in range(5):
    print(f'    {band_names[i]}: {data[i, 0, 0]:.6f}')

# 对比
print(f'\n  对比 (computePixels vs TIF):')
diffs = []
for name in band_names:
    cv = compute_values[name]
    tv = float(data[band_names.index(name), 0, 0])
    diff = abs(cv - tv)
    diffs.append(diff)
print(f'    最大差异: {max(diffs):.6f}')
print(f'    平均差异: {np.mean(diffs):.6f}')
print(f'    差异>0.001的波段数: {sum(1 for d in diffs if d > 0.001)}')

# 3. 对比有无 filterBounds 的差异
print('\n' + '=' * 70)
print('3. 对比有无 filterBounds 的差异')
print('=' * 70)

# 用一个小ROI做测试
test_roi = ee.Geometry.Rectangle([west, north - pixel_deg, west + pixel_deg, north])

# 无 filterBounds (当前代码)
emb_no_filter = (collection
                 .filterDate(f'{year}-01-01', f'{year}-12-31')
                 .mosaic()
                 .select(band_names))

# 有 filterBounds (训练JS代码的方式)
emb_with_filter = (collection
                   .filterDate(f'{year}-01-01', f'{year}-12-31')
                   .filterBounds(test_roi)
                   .mosaic()
                   .select(band_names))

# 获取单像素值
grid1 = {
    'affineTransform': {
        'scaleX': pixel_deg, 'translateX': west,
        'scaleY': -pixel_deg, 'translateY': north,
        'shearX': 0, 'shearY': 0
    },
    'dimensions': {'width': 1, 'height': 1},
    'crsCode': 'EPSG:4326'
}

try:
    pd_no = ee.data.computePixels({
        'expression': emb_no_filter, 'fileFormat': 'NPY',
        'grid': grid1, 'bandIds': band_names
    })
    arr_no = np.load(io.BytesIO(pd_no))

    pd_with = ee.data.computePixels({
        'expression': emb_with_filter, 'fileFormat': 'NPY',
        'grid': grid1, 'bandIds': band_names
    })
    arr_with = np.load(io.BytesIO(pd_with))

    if arr_no.dtype.names is not None:
        vals_no = {n: float(arr_no[n].flat[0]) for n in band_names}
        vals_with = {n: float(arr_with[n].flat[0]) for n in band_names}
    else:
        vals_no = {band_names[i]: float(arr_no.flat[i]) for i in range(len(band_names))}
        vals_with = {band_names[i]: float(arr_with.flat[i]) for i in range(len(band_names))}

    print('前10波段对比:')
    print(f'{"波段":<6} | {"无filter":>12} | {"有filter":>12} | {"差异":>12}')
    print('-' * 50)
    for i in range(10):
        name = band_names[i]
        diff = abs(vals_no[name] - vals_with[name])
        print(f'{name:<6} | {vals_no[name]:>12.6f} | {vals_with[name]:>12.6f} | {diff:>12.6f}')

    max_diff = max(abs(vals_no[n] - vals_with[n]) for n in band_names)
    print(f'\n最大差异: {max_diff:.6f}')
    if max_diff < 0.001:
        print('-> filterBounds 无影响')
    else:
        print('-> filterBounds 有影响! 可能是问题原因')
except Exception as e:
    print(f'对比失败: {e}')

# 4. 检查 GEE collection 的图像数量
print('\n' + '=' * 70)
print('4. 检查 GEE collection 图像数量')
print('=' * 70)
try:
    size_no = collection.filterDate(f'{year}-01-01', f'{year}-12-31').size().getInfo()
    size_with = collection.filterDate(f'{year}-01-01', f'{year}-12-31').filterBounds(test_roi).size().getInfo()
    print(f'{year}年全球图像数: {size_no}')
    print(f'{year}年ROI区域图像数: {size_with}')
except Exception as e:
    print(f'查询失败: {e}')

print('\n' + '=' * 70)
print('诊断完成')
print('=' * 70)
