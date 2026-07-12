"""
预测服务模块
协调GEE数据获取、模型推理、结果可视化
"""
import io
import base64
import logging
import numpy as np
from typing import Dict, Optional

from model import load_model, run_inference, InferenceConfig
from services.gee_service import fetch_embedding_imagery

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
    """
    将概率图转换为可视化PNG图片

    低概率区域透明，高概率区域显示为绿色 (水稻)

    Args:
        prob_map: 概率图, shape=(H, W), 值域[0,1]
        threshold: 二值化阈值

    Returns:
        bytes: PNG图片的字节数据
    """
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


def predict_rice(geojson: Dict, year: int = 2024) -> Dict:
    """
    完整的水稻预测流程: GEE数据获取 -> 模型推理 -> 可视化

    Args:
        geojson: GeoJSON格式的ROI多边形
        year: 数据年份

    Returns:
        dict: 预测结果
            - status: 状态 ('success' / 'error')
            - prediction_image: base64编码的PNG图片
            - bounds: 影像地理边界
            - stats: 统计信息 (水稻面积占比等)
            - message: 描述信息
    """
    try:
        # 1. 从GEE获取Satellite Embedding数据
        logger.info("Step 1: Fetching embedding imagery from GEE...")
        gee_result = fetch_embedding_imagery(geojson, year)
        image_array = gee_result['image_array']
        bounds = gee_result['bounds']
        shape = gee_result['shape']

        logger.info(f"Embedding shape: {shape}")

        # 2. 加载模型并执行推理
        logger.info("Step 2: Running model inference...")
        model = get_model()
        prob_map = run_inference(model, image_array)

        # 3. 结果可视化
        logger.info("Step 3: Generating visualization...")
        png_bytes = prob_map_to_image(prob_map)
        b64_image = base64.b64encode(png_bytes).decode('utf-8')

        # 4. 统计信息
        rice_pixels = int((prob_map >= InferenceConfig.PROBABILITY_THRESHOLD).sum())
        total_pixels = prob_map.size
        rice_ratio = rice_pixels / total_pixels if total_pixels > 0 else 0

        # 估算面积 (30m x 30m per pixel)
        pixel_area_m2 = gee_result['scale'] ** 2
        rice_area_km2 = (rice_pixels * pixel_area_m2) / 1e6

        result = {
            'status': 'success',
            'prediction_image': b64_image,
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
            'bounds': None,
            'stats': None
        }
