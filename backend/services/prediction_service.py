"""
预测服务模块
协调GEE数据获取(Patch缓存)、模型推理、结果可视化、Embedding可视化
"""
import io
import base64
import logging
import numpy as np
from typing import Dict, Optional, Tuple

from model import load_model, run_inference, InferenceConfig
from services.gee_service import fetch_embedding_imagery, fetch_embedding_rgb

logger = logging.getLogger(__name__)

# 全局模型缓存 (避免每次请求都重新加载)
_model_cache = None


def get_model():
    """获取缓存的模型实例 (单例模式)"""
    global _model_cache
    if _model_cache is None:
        logger.info("Loading UNet model for the first time...")
        _model_cache = load_model()
        logger.info(f"Model loaded successfully on {InferenceConfig.DEVICE}")
    return _model_cache


def prob_map_to_image(prob_map: np.ndarray, threshold: float = None) -> bytes:
    """将概率图转换为可视化PNG (绿色水稻区域)"""
    from PIL import Image

    if threshold is None:
        threshold = InferenceConfig.PROBABILITY_THRESHOLD

    h, w = prob_map.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    # 高概率区域: 绿色 (水稻)
    mask = prob_map >= threshold
    rgba[mask] = [46, 125, 50, 200]

    # 中等概率区域: 半透明绿色
    mid_mask = (prob_map >= threshold * 0.7) & (prob_map < threshold)
    rgba[mid_mask] = [46, 125, 50, 100]

    img = Image.fromarray(rgba, 'RGBA')
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


def embedding_to_rgb(
    image_array: np.ndarray,
    bands: Tuple[int, int, int] = (1, 16, 9),
    vmin: float = -0.3,
    vmax: float = 0.3
) -> bytes:
    """
    将64维Embedding的3个波段转为RGB可视化PNG

    类似GEE的 visParamsEmb = { min: -0.3, max: 0.3, bands: ['A01','A16','A09'] }

    Args:
        image_array: (64, H, W) numpy数组
        bands: (R_band, G_band, B_band) 波段索引 (0-based, 即A00=0, A01=1, A16=16, A09=9)
        vmin: 最小值
        vmax: 最大值

    Returns:
        bytes: PNG图片字节数据
    """
    from PIL import Image

    def normalize(arr):
        arr = np.clip(arr, vmin, vmax)
        return ((arr - vmin) / (vmax - vmin) * 255).astype(np.uint8)

    r = normalize(image_array[bands[0]])
    g = normalize(image_array[bands[1]])
    b = normalize(image_array[bands[2]])

    rgb = np.stack([r, g, b], axis=-1)  # (H, W, 3)
    img = Image.fromarray(rgb, 'RGB')
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


def fetch_embedding_preview(geojson: Dict, year: int = 2024) -> Dict:
    """
    仅获取Embedding影像并生成RGB预览 (不运行模型推理)

    使用 fetch_embedding_rgb() 只下载3个波段 (A01/A16/A09),
    避免下载完整64波段(每个patch 256×256 需45-67秒)。
    小ROI (≤0.2°×0.2°) 通常6-10秒完成。

    Returns:
        dict: embedding_image, bounds, shape
    """
    try:
        # 只下载RGB所需的3个波段
        gee_result = fetch_embedding_rgb(geojson, year)
        image_array = gee_result['image_array']  # shape=(3, H, W)
        bounds = gee_result['bounds']

        # 3波段对应 (R, G, B) = (A01, A16, A09) = 索引(0, 1, 2)
        emb_png = embedding_to_rgb(image_array, bands=(0, 1, 2))
        b64_emb = base64.b64encode(emb_png).decode('utf-8')

        return {
            'status': 'success',
            'embedding_image': b64_emb,
            'bounds': bounds,
            'shape': list(image_array.shape),
            'message': f'Embedding RGB获取成功: {image_array.shape[1]}×{image_array.shape[2]}像元, 波段A01/A16/A09'
        }
    except Exception as e:
        logger.error(f"Fetch embedding failed: {e}", exc_info=True)
        return {
            'status': 'error',
            'message': str(e),
            'embedding_image': None,
            'bounds': None
        }


def predict_rice(geojson: Dict, year: int = 2024) -> Dict:
    """
    完整的水稻预测流程: GEE数据获取 -> Embedding可视化 -> 模型推理 -> 结果可视化
    """
    try:
        # 1. 从GEE获取Satellite Embedding数据
        logger.info("Step 1: Fetching embedding imagery from GEE...")
        gee_result = fetch_embedding_imagery(geojson, year)
        image_array = gee_result['image_array']
        bounds = gee_result['bounds']
        shape = gee_result['shape']

        logger.info(f"Embedding shape: {shape}")

        # 2. Embedding可视化 (RGB预览)
        logger.info("Step 2: Generating embedding visualization...")
        emb_png = embedding_to_rgb(image_array)
        b64_emb = base64.b64encode(emb_png).decode('utf-8')

        # 3. 加载模型并执行推理
        logger.info("Step 3: Running model inference...")
        model = get_model()
        prob_map = run_inference(model, image_array)

        # 4. 结果可视化
        logger.info("Step 4: Generating prediction visualization...")
        png_bytes = prob_map_to_image(prob_map)
        b64_image = base64.b64encode(png_bytes).decode('utf-8')

        # 5. 统计信息
        rice_pixels = int((prob_map >= InferenceConfig.PROBABILITY_THRESHOLD).sum())
        total_pixels = prob_map.size
        rice_ratio = rice_pixels / total_pixels if total_pixels > 0 else 0

        pixel_area_m2 = gee_result['scale'] ** 2
        rice_area_km2 = (rice_pixels * pixel_area_m2) / 1e6

        result = {
            'status': 'success',
            'prediction_image': b64_image,
            'embedding_image': b64_emb,
            'bounds': bounds,
            'shape': list(shape),
            'stats': {
                'rice_pixels': rice_pixels,
                'total_pixels': int(total_pixels),
                'rice_ratio': round(rice_ratio, 4),
                'rice_area_km2': round(rice_area_km2, 2),
                'mean_probability': round(float(prob_map.mean()), 4),
            },
            'message': f'预测完成: 水稻面积约 {rice_area_km2:.2f} km² ({rice_ratio:.1%})'
        }

        logger.info(f"Prediction complete: {result['stats']}")
        return result

    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        return {
            'status': 'error',
            'message': str(e),
            'prediction_image': None,
            'embedding_image': None,
            'bounds': None,
            'stats': None
        }
