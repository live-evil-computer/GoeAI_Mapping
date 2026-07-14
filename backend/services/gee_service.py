"""
Google Earth Engine 服务模块
负责GEE认证、Satellite Embedding V1数据获取与格式转换
支持Patch级缓存: 256×256像素, 30m, EPSG:4326
"""
import os
import io
import math
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple

import ee

from model.config import InferenceConfig
from services.cache_service import PatchGrid, PatchCache, PatchInfo

logger = logging.getLogger(__name__)

# GEE初始化状态标记
_gee_initialized = False


def initialize_gee():
    """初始化Google Earth Engine连接"""
    global _gee_initialized

    if _gee_initialized:
        return

    service_account = os.environ.get('SERVICE_ACCOUNT_EMAIL')
    key_file = os.environ.get('SERVICE_ACCOUNT_KEY')

    if service_account and key_file:
        credentials = ee.ServiceAccountCredentials(service_account, key_file)
        ee.Initialize(credentials)
        logger.info(f"GEE initialized with service account: {service_account}")
    else:
        ee.Initialize()
        logger.info("GEE initialized with local credentials")

    _gee_initialized = True


def geojson_to_ee_geometry(geojson: Dict) -> ee.Geometry:
    """将GeoJSON几何对象转换为GEE Geometry"""
    geom_type = geojson.get('type', geojson.get('geometry', {}).get('type', 'Polygon'))
    coordinates = geojson.get('coordinates', geojson.get('geometry', {}).get('coordinates'))

    if geom_type == 'Polygon':
        return ee.Geometry.Polygon(coordinates)
    elif geom_type == 'Rectangle':
        coords = coordinates[0]
        return ee.Geometry.Rectangle([coords[0][0], coords[0][1],
                                       coords[2][0], coords[2][1]])
    else:
        raise ValueError(f"Unsupported geometry type: {geom_type}")


def download_patch(patch: PatchInfo) -> np.ndarray:
    """
    从GEE下载单个256×256 patch的Satellite Embedding数据

    使用 ee.data.computePixels (GEE内部HTTP，避免代理SSL问题)
    256×256×64bands×4bytes = 16MB < 50MB限制，可一次性下载全部64波段

    Args:
        patch: PatchInfo对象，包含地理边界信息

    Returns:
        numpy数组, shape=(64, 256, 256), float32
    """
    initialize_gee()

    year = patch.year
    band_names = InferenceConfig.BAND_NAMES
    patch_px = InferenceConfig.PATCH_PIXELS
    pixel_deg = InferenceConfig.PATCH_PIXEL_DEG

    # 加载Satellite Embedding V1年度数据
    collection = ee.ImageCollection(InferenceConfig.EMBEDDING_COLLECTION)
    embedding = (collection
                 .filterDate(f'{year}-01-01', f'{year}-12-31')
                 .mosaic()
                 .select(band_names))

    # 构建computePixels的grid参数
    grid = {
        'affineTransform': {
            'scaleX': pixel_deg,
            'translateX': patch.west,
            'scaleY': -pixel_deg,
            'translateY': patch.north,
            'shearX': 0, 'shearY': 0
        },
        'dimensions': {'width': patch_px, 'height': patch_px},
        'crsCode': 'EPSG:4326'
    }

    logger.info(f"Downloading patch {patch.patch_id} ({patch.west:.4f},{patch.south:.4f} - {patch.east:.4f},{patch.north:.4f})")

    pixel_data = ee.data.computePixels({
        'expression': embedding,
        'fileFormat': 'NPY',
        'grid': grid,
        'bandIds': band_names
    })

    arr = np.load(io.BytesIO(pixel_data))

    # computePixels NPY返回结构化数组 (H, W)，每个字段为一个波段
    # 显式按 band_names (A00-A63) 顺序 stack，保证与训练数据波段顺序一致
    if arr.dtype.names is not None:
        returned_fields = set(arr.dtype.names)
        missing = set(band_names) - returned_fields
        if missing:
            raise RuntimeError(
                f"GEE返回波段缺失: {missing} (请求: {band_names[:3]}..., 返回: {list(returned_fields)[:3]}...)"
            )
        arr = np.stack(
            [arr[name] for name in band_names], axis=0
        ).astype(np.float32)  # (C, H, W)
    else:
        arr = arr.astype(np.float32)
        if arr.ndim == 3 and arr.shape[-1] == len(band_names):
            arr = np.transpose(arr, (2, 0, 1))

    # 确保尺寸正确
    if arr.shape[1] != patch_px or arr.shape[2] != patch_px:
        # 补齐或裁剪到256×256
        arr = arr[:, :patch_px, :patch_px]
        pad_h = max(0, patch_px - arr.shape[1])
        pad_w = max(0, patch_px - arr.shape[2])
        if pad_h > 0 or pad_w > 0:
            arr = np.pad(arr, ((0, 0), (0, pad_h), (0, pad_w)), mode='reflect')

    logger.info(f"Patch {patch.patch_id} downloaded: {arr.shape}")
    return arr


def fetch_embedding_rgb(
    geojson: Dict,
    year: int = 2024,
    bands: Optional[List[str]] = None
) -> Dict:
    """
    快速获取ROI的Embedding RGB影像 (仅3波段, 用于地图可视化预览)

    直接按ROI边界下载，不切patch，避免下载完整64波段(每个patch需45-67秒)。
    256×256×3bands 仅需 6秒。

    Args:
        geojson: ROI的GeoJSON几何对象
        year: 数据年份
        bands: 3个波段名 (默认 ['A01','A16','A09'], 对应R/G/B)

    Returns:
        dict: image_array(3,H,W), bounds, shape, scale
    """
    if bands is None:
        bands = ['A01', 'A16', 'A09']

    initialize_gee()

    roi = geojson_to_ee_geometry(geojson)
    bounds_coords = roi.bounds().getInfo()['coordinates'][0]
    west = min(c[0] for c in bounds_coords)
    south = min(c[1] for c in bounds_coords)
    east = max(c[0] for c in bounds_coords)
    north = max(c[1] for c in bounds_coords)

    pixel_deg = InferenceConfig.PATCH_PIXEL_DEG

    # 计算像素尺寸
    width = max(1, int(round((east - west) / pixel_deg)))
    height = max(1, int(round((north - south) / pixel_deg)))

    # 限制最大尺寸 (3波段×512×512×8bytes = 6MB < 50MB)
    MAX_PIXELS = 512
    actual_pixel_deg = pixel_deg
    if width > MAX_PIXELS or height > MAX_PIXELS:
        scale_factor = max(width / MAX_PIXELS, height / MAX_PIXELS)
        actual_pixel_deg = pixel_deg * scale_factor
        width = min(MAX_PIXELS, max(1, int(round((east - west) / actual_pixel_deg))))
        height = min(MAX_PIXELS, max(1, int(round((north - south) / actual_pixel_deg))))
        logger.warning(
            f"ROI too large, resampling to {width}x{height} "
            f"(pixel size: {actual_pixel_deg*111320:.1f}m)"
        )

    # GEE Image
    collection = ee.ImageCollection(InferenceConfig.EMBEDDING_COLLECTION)
    embedding = (collection
                 .filterDate(f'{year}-01-01', f'{year}-12-31')
                 .mosaic()
                 .select(bands))

    grid = {
        'affineTransform': {
            'scaleX': actual_pixel_deg,
            'translateX': west,
            'scaleY': -actual_pixel_deg,
            'translateY': north,
            'shearX': 0, 'shearY': 0
        },
        'dimensions': {'width': width, 'height': height},
        'crsCode': 'EPSG:4326'
    }

    logger.info(
        f"Downloading RGB embedding {width}x{height} "
        f"({east-west:.4f}°x{north-south:.4f}°, bands={bands})..."
    )
    t0 = __import__('time').time()
    pixel_data = ee.data.computePixels({
        'expression': embedding,
        'fileFormat': 'NPY',
        'grid': grid,
        'bandIds': bands
    })
    elapsed = __import__('time').time() - t0
    logger.info(f"RGB embedding downloaded in {elapsed:.2f}s ({len(pixel_data)/1024:.1f}KB)")

    arr = np.load(io.BytesIO(pixel_data))

    # 结构化数组 (H, W) 转为 (C, H, W)，显式按请求的 bands 顺序
    if arr.dtype.names is not None:
        arr = np.stack([arr[name] for name in bands], axis=0).astype(np.float32)
    else:
        arr = arr.astype(np.float32)
        if arr.ndim == 3 and arr.shape[-1] == len(bands):
            arr = np.transpose(arr, (2, 0, 1))

    return {
        'image_array': arr,
        'bounds': {'west': west, 'south': south, 'east': east, 'north': north},
        'shape': arr.shape,
        'scale': actual_pixel_deg * 111320,
    }


def fetch_embedding_imagery(geojson: Dict, year: int = 2024,
                            progress_callback=None) -> Dict:
    """
    获取指定ROI的Satellite Embedding影像 (带缓存, 完整64波段)

    流程:
    1. 计算ROI覆盖的patch网格
    2. 查询本地缓存
    3. 缺失的patches从GEE下载并缓存 (每patch 256×256×64bands, 约45-67秒)
    4. 拼接所有patches并裁剪到ROI

    注意: 仅用于模型推理(需要64波段输入)。RGB可视化请用 fetch_embedding_rgb()。

    Args:
        geojson: GeoJSON格式的ROI多边形
        year: 数据年份
        progress_callback: 可选回调 fn(current, total, message)，用于报告下载进度

    Returns:
        dict: image_array(64,H,W), bounds, shape, scale
    """
    # 获取ROI边界
    roi = geojson_to_ee_geometry(geojson)
    bounds = roi.bounds().getInfo()['coordinates'][0]
    west = min(c[0] for c in bounds)
    south = min(c[1] for c in bounds)
    east = max(c[0] for c in bounds)
    north = max(c[1] for c in bounds)

    logger.info(f"ROI bounds: ({west:.4f},{south:.4f} - {east:.4f},{north:.4f})")

    # 计算覆盖的patches
    patches = PatchGrid.get_roi_patches(west, south, east, north, year)
    logger.info(f"ROI covers {len(patches)} patches ({year})")

    # 初始化缓存
    cache = PatchCache()

    # 检查缓存
    cached_patches, missing_patches = cache.check_patches(patches)

    # 下载缺失的patches
    if missing_patches:
        total_missing = len(missing_patches)
        logger.info(f"Downloading {total_missing} missing patches from GEE...")
        for i, patch in enumerate(missing_patches):
            try:
                arr = download_patch(patch)
                cache.save_patch(patch, arr)
            except Exception as e:
                logger.error(f"Failed to download patch {patch.patch_id}: {e}")
                arr = np.zeros((InferenceConfig.EMBEDDING_BANDS,
                                InferenceConfig.PATCH_PIXELS,
                                InferenceConfig.PATCH_PIXELS), dtype=np.float32)
                cache.save_patch(patch, arr)
            finally:
                patch.cached = True
                cached_patches.append(patch)
                if progress_callback:
                    progress_callback(i + 1, total_missing,
                                      f"下载 patch {i+1}/{total_missing}")
    else:
        logger.info("All patches cached, using local data")
        if progress_callback:
            progress_callback(1, 1, "所有 patches 已缓存")

    # 拼接patches并裁剪到ROI (返回与像素精确对齐的实际地理边界，避免叠加位移)
    image_array, actual_bounds = cache.assemble_patches(cached_patches, (west, south, east, north))

    result = {
        'image_array': image_array,
        'bounds': actual_bounds,
        'shape': image_array.shape,
        'scale': InferenceConfig.EMBEDDING_SCALE,
    }

    logger.info(f"Embedding assembled: {image_array.shape}")
    return result
