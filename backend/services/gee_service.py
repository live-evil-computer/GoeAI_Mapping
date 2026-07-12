"""
Google Earth Engine 服务模块
负责GEE认证、Satellite Embedding V1数据获取与格式转换
"""
import os
import io
import math
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple

import ee

from model.config import InferenceConfig

logger = logging.getLogger(__name__)

# GEE初始化状态标记
_gee_initialized = False


def initialize_gee():
    """
    初始化Google Earth Engine连接

    支持两种认证方式:
    1. 服务账户认证 (生产环境推荐): 通过环境变量 SERVICE_ACCOUNT_KEY 配置
    2. 本地凭据认证 (开发环境): 使用 earthengine authenticate

    环境变量:
        SERVICE_ACCOUNT_EMAIL: GEE服务账户邮箱
        SERVICE_ACCOUNT_KEY: GEE服务账户私钥文件路径 (.json)
    """
    global _gee_initialized

    if _gee_initialized:
        return

    service_account = os.environ.get('SERVICE_ACCOUNT_EMAIL')
    key_file = os.environ.get('SERVICE_ACCOUNT_KEY')

    if service_account and key_file:
        # 服务账户认证 (生产环境)
        credentials = ee.ServiceAccountCredentials(service_account, key_file)
        ee.Initialize(credentials)
        logger.info(f"GEE initialized with service account: {service_account}")
    else:
        # 本地凭据认证 (开发环境)
        ee.Initialize()
        logger.info("GEE initialized with local credentials")

    _gee_initialized = True


def geojson_to_ee_geometry(geojson: Dict) -> ee.Geometry:
    """
    将GeoJSON几何对象转换为GEE Geometry

    Args:
        geojson: GeoJSON字典, 包含 type 和 coordinates

    Returns:
        ee.Geometry: GEE几何对象
    """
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


def fetch_embedding_imagery(geojson: Dict, year: int = 2024) -> Dict:
    """
    获取指定ROI的Satellite Embedding V1影像

    从GEE获取64维卫星嵌入数据，转换为NumPy数组供模型推理使用

    Args:
        geojson: GeoJSON格式的ROI多边形
        year: 获取数据的年份 (默认2024)

    Returns:
        dict: 包含以下字段:
            - image_array: numpy数组, shape=(64, H, W), float32
            - bounds: dict, 影像地理边界 {west, south, east, north}
            - shape: tuple, (bands, height, width)
            - transform: 仿射变换参数
    """
    initialize_gee()

    roi = geojson_to_ee_geometry(geojson)

    # 加载Satellite Embedding V1年度数据
    collection = ee.ImageCollection(InferenceConfig.EMBEDDING_COLLECTION)
    embedding = (collection
                 .filterDate(f'{year}-01-01', f'{year}-12-31')
                 .filterBounds(roi)
                 .mosaic())

    # 选择64个波段 (A00-A63)
    band_names = [f'A{i:02d}' for i in range(0, 64)]
    embedding = embedding.select(band_names)

    # 获取ROI边界
    bounds = roi.bounds().getInfo()['coordinates'][0]
    west = min(c[0] for c in bounds)
    south = min(c[1] for c in bounds)
    east = max(c[0] for c in bounds)
    north = max(c[1] for c in bounds)

    # 计算影像尺寸 (基于30m分辨率)
    scale = InferenceConfig.EMBEDDING_SCALE
    width = int(math.ceil((east - west) * 111000 * math.cos(math.radians(north)) / scale))
    height = int(math.ceil((north - south) * 111000 / scale))

    # 限制最大尺寸，防止内存溢出
    max_dim = 4096
    if width > max_dim or height > max_dim:
        ratio = max_dim / max(width, height)
        width = int(width * ratio)
        height = int(height * ratio)
        logger.warning(f"Image too large, resized to {width}x{height}")

    logger.info(f"Fetching embedding: {width}x{height} pixels, 64 bands")

    try:
        # 方式1: 使用 ee.data.computePixels (GEE内部HTTP，避免代理SSL问题)
        # 分批下载 (每批32波段，避免超过GEE 50MB响应限制)
        pixel_deg = scale / 111320.0

        grid = {
            'affineTransform': {
                'scaleX': pixel_deg,
                'translateX': west,
                'scaleY': -pixel_deg,
                'translateY': north,
                'shearX': 0, 'shearY': 0
            },
            'dimensions': {'width': width, 'height': height},
            'crsCode': 'EPSG:4326'
        }

        # 分批: 每32个波段一批
        batch_size = 32
        all_arrays = []

        for batch_start in range(0, 64, batch_size):
            batch_end = min(batch_start + batch_size, 64)
            batch_bands = band_names[batch_start:batch_end]

            # 只选择该批的波段，减小请求体积
            batch_image = embedding.select(batch_bands)

            logger.info(f"Downloading bands {batch_start}-{batch_end-1} via computePixels...")
            pixel_data = ee.data.computePixels({
                'expression': batch_image,
                'fileFormat': 'NPY',
                'grid': grid,
                'bandIds': batch_bands
            })

            batch_arr = np.load(io.BytesIO(pixel_data))

            # computePixels NPY返回结构化数组 (H, W)，每个字段为一个波段
            # 转为常规 (C, H, W) float32数组
            if batch_arr.dtype.names is not None:
                # 结构化数组: stack各字段
                field_names = batch_arr.dtype.names
                batch_arr = np.stack(
                    [batch_arr[f] for f in field_names], axis=0
                ).astype(np.float32)  # (C, H, W)
            else:
                # 普通数组: (H, W, C) -> (C, H, W)
                batch_arr = batch_arr.astype(np.float32)
                if batch_arr.ndim == 3:
                    if batch_arr.shape[-1] == len(batch_bands):
                        batch_arr = np.transpose(batch_arr, (2, 0, 1))

            all_arrays.append(batch_arr)
            logger.info(f"Batch {batch_start}-{batch_end-1}: {batch_arr.shape}")

        # 合并所有批次
        image_array = np.concatenate(all_arrays, axis=0)  # (64, H, W)
        logger.info(f"Downloaded all 64 bands: {image_array.shape}")

    except Exception as e:
        logger.warning(f"computePixels failed: {e}, trying getDownloadURL")
        # 方式2: getDownloadURL + requests
        import requests
        pixel_deg = scale / 111320.0
        crs_transform = f'[{pixel_deg}, 0, {west}, 0, {-pixel_deg}, {north}]'
        band_selectors = [{'id': b} for b in band_names]

        url = embedding.getDownloadURL({
            'name': 'embedding',
            'bands': band_selectors,
            'crs': 'EPSG:4326',
            'crs_transform': crs_transform,
            'dimensions': [width, height],
            'format': 'NPY'
        })
        response = requests.get(url, timeout=300)
        result_arr = np.load(io.BytesIO(response.content)).astype(np.float32)
        if result_arr.ndim == 3:
            if result_arr.shape[-1] == 64:
                image_array = np.transpose(result_arr, (2, 0, 1))
            else:
                image_array = result_arr
        else:
            raise ValueError(f"Unexpected array shape: {result_arr.shape}")

    result = {
        'image_array': image_array,
        'bounds': {
            'west': west, 'south': south,
            'east': east, 'north': north
        },
        'shape': image_array.shape,
        'scale': scale,
    }

    logger.info(f"Embedding fetched successfully: {image_array.shape}")
    return result


def _fetch_via_download_url(image, band_names, roi, width, height, scale):
    """
    备选方案: 通过getDownloadURL获取影像数据
    只用 region + format (GEE自动使用影像默认投影/scale)
    """
    import requests

    arrays = []

    for band_name in band_names:
        url = image.select(band_name).getDownloadURL({
            'name': band_name,
            'bands': [band_name],
            'region': roi,
            'format': 'NPY'
        })

        response = requests.get(url, timeout=120)
        arr = np.load(io.BytesIO(response.content)).astype(np.float32)
        arrays.append(arr)
        logger.info(f"Downloaded band {band_name}: {arr.shape}")

    # 确保所有波段尺寸一致
    shapes = [a.shape for a in arrays]
    if len(set(shapes)) > 1:
        min_h = min(s[0] for s in shapes)
        min_w = min(s[1] for s in shapes)
        arrays = [a[:min_h, :min_w] for a in arrays]

    return np.stack(arrays, axis=0)
