"""
训练数据预处理模块 (APD-DL v2.2 · SE-V1 64波段)
从 GEE 下载 Satellite Embedding V1 (SE-V1) + TriMask-RVW 先验伪标签 → 256×256 切块 + sanitize_image 清洗 → 存储

光学影像（Sentinel-2/Landsat/HLSS30）仅用于 TriMask-RVW 伪标签生成，不存储到本地。

存储目录结构:
  training_data/
    datasets.json                         # 中心元数据注册表
    {name}_npz/                           # APD-DL v2.2 高速 PatchStore 容器 (img/label/gt/row/col)
    {name}_image_patches/                 # 训练影像 GeoTIFF (Satellite Embedding V1, 64×256×256)
    {name}_label_patches/                 # 初始伪标签 GeoTIFF (TriMask-RVW, 0/1/2)
    {name}_label_pseudo/                  # PGPLR 迭代更新后的最新伪标签 GeoTIFF
"""
import os
import io
import json
import time
import logging
import numpy as np
import rasterio
from rasterio.transform import from_origin
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, TimeoutError

import ee

from model.config import InferenceConfig
from training.dataset import sanitize_image
from services.gee_training import (
    _load_optical_collection,
    _compute_vegetation_indices,
    _to_cie_xy,
    generate_tri_mask_rvw,
    _compute_pseudo_label_stats,
    download_region_raw,
    generate_pseudo_label_rgb,
    AVAILABLE_SOURCES,
)

logger = logging.getLogger(__name__)

# ==================== 配置 ====================
TRAINING_DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'training_data'
)
DATASETS_JSON = os.path.join(TRAINING_DATA_DIR, 'datasets.json')
PATCH_SIZE = 256


def _load_datasets_json() -> Dict:
    """加载中心元数据注册表"""
    os.makedirs(TRAINING_DATA_DIR, exist_ok=True)
    if os.path.exists(DATASETS_JSON):
        with open(DATASETS_JSON, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def _save_datasets_json(data: Dict):
    """保存中心元数据注册表"""
    os.makedirs(TRAINING_DATA_DIR, exist_ok=True)
    with open(DATASETS_JSON, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def list_datasets() -> List[Dict]:
    """列出所有已准备的训练数据集（自动扫描磁盘目录双向同步）"""
    all_data = _load_datasets_json()
    changed = False

    # 1. 清理已删除的 dataset（注册表有记录但磁盘目录已不存在）
    for name in list(all_data.keys()):
        img_dir = os.path.join(TRAINING_DATA_DIR, f'{name}_image_patches')
        npz_dir = os.path.join(TRAINING_DATA_DIR, f'{name}_npz')
        if not os.path.exists(img_dir) and not os.path.exists(npz_dir):
            del all_data[name]
            changed = True
            logger.info(f"Removed stale dataset from registry: {name} (directory not found)")

    # 2. 扫描磁盘上的 *_image_patches 或 *_npz 目录，自动注册未记录的 dataset
    if os.path.exists(TRAINING_DATA_DIR):
        for entry in os.listdir(TRAINING_DATA_DIR):
            if entry.endswith('_image_patches') or entry.endswith('_npz'):
                name = entry[:-len('_image_patches')] if entry.endswith('_image_patches') else entry[:-len('_npz')]
                if name not in all_data:
                    scan_dir = os.path.join(TRAINING_DATA_DIR, entry)
                    patch_files = [f for f in os.listdir(scan_dir)
                                   if f.endswith(('.tif', '.npy', '.npz'))]
                    all_data[name] = {
                        'year': 0,
                        'sources': [],
                        'training_image': 'EMBEDDING_V1',
                        'modality': 'sev1',
                        'date_start': '',
                        'date_end': '',
                        'num_patches': len(patch_files),
                        'file_size_mb': 0,
                        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                    }
                    changed = True
                    logger.info(f"Auto-registered dataset from disk: {name} ({len(patch_files)} patches)")
    if changed:
        _save_datasets_json(all_data)

    datasets = []
    for name, meta in all_data.items():
        img_dir = os.path.join(TRAINING_DATA_DIR, f'{name}_image_patches')
        npz_dir = os.path.join(TRAINING_DATA_DIR, f'{name}_npz')
        image_count = 0
        if os.path.exists(img_dir):
            image_count = len([f for f in os.listdir(img_dir)
                              if f.startswith('image_') and (f.endswith('.tif') or f.endswith('.npy'))])
        elif os.path.exists(npz_dir):
            image_count = len([f for f in os.listdir(npz_dir) if f.endswith('.npz')])
        datasets.append({'name': name, 'num_patches': image_count, **meta})
    return sorted(datasets, key=lambda d: d.get('created_at', ''), reverse=True)


def delete_dataset(dataset_name: str) -> bool:
    """删除训练数据集 (所有关联目录 + 元数据)"""
    import shutil

    all_data = _load_datasets_json()
    if dataset_name not in all_data:
        return False

    for suffix in ['_image_patches', '_label_patches', '_label_pseudo', '_gt_patches', '_npz']:
        dir_path = os.path.join(TRAINING_DATA_DIR, f'{dataset_name}{suffix}')
        if os.path.exists(dir_path):
            shutil.rmtree(dir_path)

    # 从注册表移除
    del all_data[dataset_name]
    _save_datasets_json(all_data)
    logger.info(f"Dataset deleted: {dataset_name}")
    return True


def prepare_training_data(
    geojson: Dict,
    year: int,
    date_start: str,
    date_end: str,
    sources: List[str],
    dataset_name: Optional[str] = None,
    training_image_source: str = 'EMBEDDING_V1',
    progress_callback=None,
) -> Dict:
    """
    完整的训练数据准备流程:

    1. GEE: 光学影像合成 → TriMask-RVW 伪标签 (不存储光学影像)
    2. GEE: 训练影像下载 (Satellite Embedding V1)
    3. 本地: 256×256 切分 + NaN 过滤 + 存储

    Args:
        geojson: ROI GeoJSON
        year: 数据年份
        date_start: 水稻移栽期起始 'YYYY-MM-DD'
        date_end: 水稻移栽期结束 'YYYY-MM-DD'
        sources: 卫星源列表 ['SENTINEL_2', 'LANDSAT_8', ...]
        dataset_name: 训练集名称 (None 则自动生成)
        training_image_source: 训练影像源 (默认 EMBEDDING_V1)
        progress_callback: fn(current_step, total_steps, message)

    Returns:
        dict: {dataset_name, num_patches, label_stats, bounds, ...}
    """
    from services.gee_service import initialize_gee, geojson_to_ee_geometry

    initialize_gee()
    roi = geojson_to_ee_geometry(geojson)

    # 获取 ROI 边界
    bounds_coords = roi.bounds().getInfo()['coordinates'][0]
    west = min(c[0] for c in bounds_coords)
    south = min(c[1] for c in bounds_coords)
    east = max(c[0] for c in bounds_coords)
    north = max(c[1] for c in bounds_coords)
    bounds = {'west': west, 'south': south, 'east': east, 'north': north}

    if dataset_name is None:
        # 自动生成: 年份_区域简称_卫星源首字母
        ds_name = f"{year}_CA"
        if sources:
            ds_name += ''.join([s[0] for s in sorted(sources)])
        dataset_name = ds_name

    total_steps = 5

    # ===== Step 1: 生成伪标签 (纯 GEE 计算, 不下载光学影像) =====
    if progress_callback:
        progress_callback(1, total_steps, '加载光学影像...')

    logger.info(f"Loading optical imagery: {sources}, {date_start}~{date_end}")
    composite = _load_optical_collection(roi, date_start, date_end, sources)
    composite = _compute_vegetation_indices(composite)
    composite = _to_cie_xy(composite)

    if progress_callback:
        progress_callback(2, total_steps, '生成 TriMask-RVW 伪标签...')

    tri_mask = generate_tri_mask_rvw(composite)
    label_stats = _compute_pseudo_label_stats(tri_mask, roi)

    logger.info(f"Pseudo-label stats: {label_stats}")

    # ===== Step 2: 下载伪标签数组 =====
    if progress_callback:
        progress_callback(3, total_steps, '下载伪标签...')

    pixel_deg = InferenceConfig.PATCH_PIXEL_DEG
    label_array = download_region_raw(
        tri_mask, bounds, scale_deg=pixel_deg,
        band_ids=['TriMask_RVW'], dtype='uint8',
        max_pixels_per_dim=2048,
    )
    if label_array.ndim == 3:
        label_array = label_array[0]
    label_array = label_array.astype(np.uint8)

    # ===== Step 3-4: 逐 patch 下载训练影像 + 保存 =====
    # 不使用 download_region_raw 下载完整区域（computePixels 对大区域不可靠）
    # 改为逐 256×256 patch 下载，与预测模式使用完全一致的方式

    if training_image_source in ('EMBEDDING_V1', 'SEV1', 'sev1'):
        band_names = InferenceConfig.BAND_NAMES
        collection = ee.ImageCollection(InferenceConfig.EMBEDDING_COLLECTION)
        training_image = (collection
                          .filterDate(f'{year}-01-01', f'{year}-12-31')
                          .mosaic()
                          .select(band_names))
    else:
        raise ValueError(f"Unknown training image source: {training_image_source} (only SE-V1 EMBEDDING_V1 supported)")

    # 确保输出目录存在
    img_patches_dir = os.path.join(TRAINING_DATA_DIR, f'{dataset_name}_image_patches')
    lbl_patches_dir = os.path.join(TRAINING_DATA_DIR, f'{dataset_name}_label_patches')
    npz_patches_dir = os.path.join(TRAINING_DATA_DIR, f'{dataset_name}_npz')
    os.makedirs(img_patches_dir, exist_ok=True)
    os.makedirs(lbl_patches_dir, exist_ok=True)
    os.makedirs(npz_patches_dir, exist_ok=True)

    # 预扫描 label 找出所有有效 patch 位置（跳过 label 含 255 的）
    patch_positions = []
    for row_off in range(0, label_array.shape[0], PATCH_SIZE):
        for col_off in range(0, label_array.shape[1], PATCH_SIZE):
            if row_off + PATCH_SIZE > label_array.shape[0]:
                continue
            if col_off + PATCH_SIZE > label_array.shape[1]:
                continue
            lbl_patch = label_array[row_off:row_off+PATCH_SIZE, col_off:col_off+PATCH_SIZE]
            if np.any(lbl_patch == 255):
                continue
            patch_positions.append((row_off, col_off))

    logger.info(f"Pre-scanned {len(patch_positions)} label-valid patch positions "
                f"(from {label_array.shape[0]}x{label_array.shape[1]} array)")

    total_steps_for_dl = len(patch_positions)
    patch_id = 0
    total_size_bytes = 0
    nan_skip = zero_skip = dl_fail = 0

    for i, (row_off, col_off) in enumerate(patch_positions):
        if progress_callback:
            progress_callback(i + 1, total_steps_for_dl,
                              f'下载 patch {i+1}/{total_steps_for_dl}')

        patch_west = bounds['west'] + col_off * pixel_deg
        patch_north = bounds['north'] - row_off * pixel_deg

        grid = {
            'affineTransform': {
                'scaleX': pixel_deg, 'translateX': patch_west,
                'scaleY': -pixel_deg, 'translateY': patch_north,
                'shearX': 0, 'shearY': 0
            },
            'dimensions': {'width': PATCH_SIZE, 'height': PATCH_SIZE},
            'crsCode': 'EPSG:4326'
        }

        try:
            # 每个 patch 下载不超过 250s（用线程超时控制）
            def _do_compute():
                return ee.data.computePixels({
                    'expression': training_image,
                    'fileFormat': 'NPY',
                    'grid': grid,
                    'bandIds': band_names,
                })
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(_do_compute)
                try:
                    pixel_data = future.result(timeout=250)
                except TimeoutError:
                    logger.error(f"Patch [{i}] ({patch_west:.4f},{patch_north:.4f}) "
                                 f"download timed out (>250s)")
                    dl_fail += 1
                    continue
            arr = np.load(io.BytesIO(pixel_data))

            if arr.dtype.names is not None:
                emb_patch = np.stack(
                    [arr[name].astype(np.float32) for name in band_names
                     if name in arr.dtype.names],
                    axis=0
                )
                if emb_patch.shape[0] < len(band_names):
                    logger.warning(f"Patch {i}: only {emb_patch.shape[0]}/{len(band_names)} bands")
                    dl_fail += 1
                    continue
            else:
                emb_patch = arr.astype(np.float32)
                if emb_patch.ndim == 2:
                    emb_patch = emb_patch[np.newaxis, :, :]
                elif emb_patch.ndim == 3 and emb_patch.shape[-1] == len(band_names):
                    emb_patch = np.transpose(emb_patch, (2, 0, 1))

            lbl_patch = label_array[row_off:row_off+PATCH_SIZE, col_off:col_off+PATCH_SIZE]

            # APD-DL v2.2: 先对全部非有限像素做波段级中位数清洗，若清洗后全为 0 则丢弃
            if not np.isfinite(emb_patch).any():
                nan_skip += 1
                continue
            emb_clean = sanitize_image(emb_patch)
            if not np.any(emb_clean != 0):
                zero_skip += 1
                continue

            img_path = os.path.join(img_patches_dir, f'image_{patch_id:04d}.tif')
            lbl_path = os.path.join(lbl_patches_dir, f'label_{patch_id:04d}.tif')
            npz_path = os.path.join(npz_patches_dir, f'{dataset_name}_sev1_r{row_off:04d}_c{col_off:04d}.npz')
            _save_geotiff(img_path, emb_clean,
                          patch_west, patch_north, pixel_deg, PATCH_SIZE)
            _save_geotiff(lbl_path, lbl_patch.astype(np.uint8),
                          patch_west, patch_north, pixel_deg, PATCH_SIZE)
            np.savez_compressed(
                npz_path,
                img=emb_clean,
                label=lbl_patch.astype(np.uint8),
                gt=np.full(lbl_patch.shape, 255, dtype=np.uint8),
                row=np.int32(row_off),
                col=np.int32(col_off),
            )
            total_size_bytes += os.path.getsize(img_path) + os.path.getsize(lbl_path) + os.path.getsize(npz_path)
            patch_id += 1

        except Exception as e:
            logger.error(f"Patch [{i}] ({patch_west:.4f},{patch_north:.4f}) download failed: {e}")
            dl_fail += 1
            continue

    num_patches = patch_id
    total_size_mb = total_size_bytes / (1024 * 1024)
    logger.info(f"Patch download done: saved={num_patches}, NaN={nan_skip}, "
                f"zero={zero_skip}, dl_fail={dl_fail}, {total_size_mb:.1f}MB")

    # ===== Step 5: 注册到中心元数据 =====
    all_data = _load_datasets_json()
    all_data[dataset_name] = {
        'year': year,
        'sources': sources,
        'training_image': training_image_source,
        'modality': 'sev1',
        'in_channels': 64,
        'date_start': date_start,
        'date_end': date_end,
        'bounds': bounds,
        'num_patches': num_patches,
        'label_stats': label_stats,
        'file_size_mb': round(total_size_mb, 1),
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    _save_datasets_json(all_data)

    logger.info(f"Training dataset ready: {dataset_name}, {num_patches} patches")

    return {
        'dataset_name': dataset_name,
        'num_patches': num_patches,
        'label_stats': label_stats,
        'bounds': bounds,
        'file_size_mb': round(total_size_mb, 1),
    }


def _cut_patches(
    embedding: np.ndarray,          # (C, H, W)
    label: np.ndarray,              # (H, W)
    img_patches_dir: str,           # {name}_image_patches/
    lbl_patches_dir: str,           # {name}_label_patches/
) -> Tuple[int, float]:
    """
    将影像和标签切成 256×256 非重叠 patch，过滤无效 patch

    过滤条件 (与 py_code.txt 第117行一致):
      - embedding 包含 NaN → 跳过
      - embedding 全波段为 0 → 跳过
      - label 包含 fill=255 → 跳过
      - 边缘不完整 → 跳过

    Returns:
        (num_patches, total_size_mb)
    """
    c, h, w = embedding.shape
    patch_id = 0
    total_size_bytes = 0

    # 诊断计数器
    total_patch_slots = 0
    edge_skip = 0
    nan_skip = 0
    zero_skip = 0
    fill255_skip = 0

    for row_off in range(0, h, PATCH_SIZE):
        for col_off in range(0, w, PATCH_SIZE):
            if row_off + PATCH_SIZE > h or col_off + PATCH_SIZE > w:
                edge_skip += 1
                continue
            total_patch_slots += 1

            emb_patch = embedding[:, row_off:row_off+PATCH_SIZE, col_off:col_off+PATCH_SIZE]
            lbl_patch = label[row_off:row_off+PATCH_SIZE, col_off:col_off+PATCH_SIZE]

            # --- 过滤条件 ---
            if np.any(np.isnan(emb_patch)):
                nan_skip += 1
                continue
            if np.all(emb_patch == 0):
                zero_skip += 1
                continue
            if np.any(lbl_patch == 255):
                fill255_skip += 1
                continue

            # --- 保存 ---
            img_path = os.path.join(img_patches_dir, f'image_{patch_id:04d}.npy')
            lbl_path = os.path.join(lbl_patches_dir, f'label_{patch_id:04d}.npy')

            np.save(img_path, emb_patch.astype(np.float32))
            np.save(lbl_path, lbl_patch.astype(np.uint8))

            total_size_bytes += os.path.getsize(img_path) + os.path.getsize(lbl_path)
            patch_id += 1

    total_size_mb = total_size_bytes / (1024 * 1024)
    logger.info(f"Cut patches: array=({c},{h},{w}), slots={total_patch_slots}, "
                f"edge={edge_skip}, NaN={nan_skip}, zero={zero_skip}, fill255={fill255_skip}, "
                f"saved={patch_id}, {total_size_mb:.1f}MB")
    return patch_id, total_size_mb


def _save_geotiff(
    path: str, data: np.ndarray,
    west: float, north: float,
    pixel_deg: float, size: int
):
    """保存为 GeoTIFF (与 py_code.txt 兼容)

    Args:
        path: 输出路径 (.tif)
        data: (C,H,W) float32 或 (H,W) uint8
        west, north: 左上角经纬度
        pixel_deg: 像素分辨率 (度)
        size: 图像尺寸 (256)
    """
    if data.ndim == 2:
        h, w = data.shape
        count = 1
        dtype_out = data.dtype
    else:
        c, h, w = data.shape
        count = c
        dtype_out = 'float32'
        data = data.astype(np.float32)

    transform = from_origin(west, north, pixel_deg, pixel_deg)

    profile = {
        'driver': 'GTiff',
        'height': h, 'width': w,
        'count': count,
        'dtype': dtype_out,
        'crs': 'EPSG:4326',
        'transform': transform,
        'compress': 'lzw',
    }

    with rasterio.open(path, 'w', **profile) as dst:
        if count == 1:
            dst.write(data, 1)
        else:
            dst.write(data)


def generate_label_preview(
    geojson: Dict,
    year: int,
    date_start: str,
    date_end: str,
    sources: List[str],
    max_dim: int = 1024,
) -> Dict:
    """
    快速生成伪标签 RGB 预览图 (不解patch，不下载 Embedding，不存储光学影像)

    Returns:
        dict: {status, label_image(base64), bounds, label_stats, shape}
    """
    from services.gee_service import initialize_gee, geojson_to_ee_geometry
    import base64
    from PIL import Image

    initialize_gee()
    roi = geojson_to_ee_geometry(geojson)

    bounds_coords = roi.bounds().getInfo()['coordinates'][0]
    west = min(c[0] for c in bounds_coords)
    south = min(c[1] for c in bounds_coords)
    east = max(c[0] for c in bounds_coords)
    north = max(c[1] for c in bounds_coords)
    bounds = {'west': west, 'south': south, 'east': east, 'north': north}

    pixel_deg = InferenceConfig.PATCH_PIXEL_DEG
    width = max(1, int(round((east - west) / pixel_deg)))
    height = max(1, int(round((north - south) / pixel_deg)))

    if max(width, height) > max_dim:
        scale_factor = max(width, height) / max_dim
        pixel_deg = pixel_deg * scale_factor

    composite = _load_optical_collection(roi, date_start, date_end, sources)
    composite = _compute_vegetation_indices(composite)
    composite = _to_cie_xy(composite)
    tri_mask = generate_tri_mask_rvw(composite)

    label_stats = _compute_pseudo_label_stats(tri_mask, roi)

    label_array = download_region_raw(
        tri_mask, bounds, scale_deg=pixel_deg,
        band_ids=['TriMask_RVW'], dtype='uint8',
        max_pixels_per_dim=2048,
    )
    if label_array.ndim == 3:
        label_array = label_array[0]

    rgb = generate_pseudo_label_rgb(label_array.astype(np.uint8))
    img = Image.fromarray(np.transpose(rgb, (1, 2, 0)))

    buf = io.BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode('utf-8')

    return {
        'status': 'success',
        'label_image': b64,
        'bounds': bounds,
        'label_stats': label_stats,
        'shape': list(label_array.shape),
    }
