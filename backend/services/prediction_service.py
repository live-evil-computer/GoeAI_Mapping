"""
预测服务模块
协调GEE数据获取(Patch缓存)、模型推理、结果可视化、Embedding可视化

注意: 本模块使用懒加载模式引入 model 包(内部依赖 torch)，确保
FastAPI 能在 import 此文件时快速启动，torch 相关导入延迟到第一次需要使用模型时。
"""
import io
import base64
import logging
import numpy as np
from typing import Dict, Optional, Tuple

from services.gee_service import fetch_embedding_imagery, fetch_embedding_rgb

logger = logging.getLogger(__name__)

# ---------- 懒加载 helper ----------
def _lazy_model():
    """延迟导入 model 包 (触发 torch 加载)"""
    import model as _m
    return _m

def _get_config():
    """延迟获取 InferenceConfig"""
    return _lazy_model().InferenceConfig

def _get_default_arch():
    return _get_config().DEFAULT_ARCH

def _get_default_weight():
    return _get_config().DEFAULT_WEIGHT

# 全局模型缓存 (支持多架构/多权重)
_model_cache: Dict[str, object] = {}
_current_arch: Optional[str] = None
_current_weight: Optional[str] = None


def _ensure_defaults():
    """确保 _current_arch / _current_weight 被初始化 (只做一次)"""
    global _current_arch, _current_weight
    if _current_arch is None:
        cfg = _get_config()
        _current_arch = cfg.DEFAULT_ARCH
        _current_weight = cfg.DEFAULT_WEIGHT


def get_model(arch_name: str = None, weight_name: str = None):
    """
    获取模型实例 (缓存)

    Args:
        arch_name: 架构名称，默认使用当前选中的架构
        weight_name: 权重文件名，默认使用当前选中的权重

    Returns:
        加载好权重的模型
    """
    global _current_arch, _current_weight
    _ensure_defaults()
    if arch_name is None:
        arch_name = _current_arch
    if weight_name is None:
        weight_name = _current_weight

    cache_key = f"{arch_name}|{weight_name}"

    if cache_key not in _model_cache:
        logger.info(f"Loading model: {arch_name}/{weight_name}")
        _model_cache[cache_key] = _lazy_model().load_model(arch_name, weight_name)
        logger.info(f"Model loaded successfully")
        return _model_cache[cache_key]

    return _model_cache[cache_key]

def select_model(arch_name: str, weight_name: str) -> Dict:
    """
    切换当前模型

    Args:
        arch_name: 架构名称 (如 'unet')
        weight_name: 权重文件名 (如 'unet64_V3_round7.pth')

    Returns:
        dict: 切换结果信息
    """
    global _current_arch, _current_weight

    # 预加载模型 (验证权重文件和架构兼容性)
    cache_key = f"{arch_name}|{weight_name}"
    if cache_key not in _model_cache:
        get_model(arch_name, weight_name)

    _current_arch = arch_name
    _current_weight = weight_name
    logger.info(f"Model switched to: {arch_name}/{weight_name}")

    return {
        'arch': arch_name,
        'weight': weight_name,
        'status': 'success'
    }


def get_current_model_info() -> Dict:
    """获取当前模型信息"""
    _ensure_defaults()
    return {
        'arch': _current_arch,
        'weight': _current_weight,
    }


def scan_architectures():
    """列举所有可用架构和权重"""
    return _lazy_model().scan_architectures()


def _jet_rgba(prob_map: np.ndarray, alpha: float = 0.85) -> np.ndarray:
    """
    将概率图 (H, W) 值域[0,1] 转换为 jet 色彩 RGBA 数组 (H, W, 4) uint8

    jet 映射: 蓝(0) → 青(0.25) → 绿(0.5) → 黄(0.75) → 红(1)
    """
    v = np.clip(prob_map, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    a = np.full_like(v, alpha)
    return (np.stack([r, g, b, a], axis=-1) * 255).astype(np.uint8)


def prob_map_to_heatmap(prob_map: np.ndarray) -> bytes:
    """将概率图转换为 jet 色彩热力图 PNG (RGBA)，用于展示概率分布"""
    from PIL import Image
    rgba = _jet_rgba(prob_map, alpha=0.85)
    img = Image.fromarray(rgba, 'RGBA')
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


def prob_map_to_binary(prob_map: np.ndarray, threshold: float = None) -> bytes:
    """将概率图按阈值转换为二元分类 PNG (绿色水稻 / 透明)"""
    from PIL import Image
    if threshold is None:
        threshold = _get_config().PROBABILITY_THRESHOLD
    h, w = prob_map.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    mask = prob_map >= threshold
    rgba[mask] = [46, 125, 50, 200]
    img = Image.fromarray(rgba, 'RGBA')
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


def prob_map_to_image(prob_map: np.ndarray, threshold: float = None) -> bytes:
    """兼容旧接口: 返回二元分类图"""
    return prob_map_to_binary(prob_map, threshold)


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


def download_imagery(geojson: Dict, year: int = 2024,
                     progress_callback=None) -> Dict:
    """
    下载64波段影像 + 生成RGB预览 (不执行推理)

    Args:
        geojson: ROI GeoJSON
        year: 数据年份
        progress_callback: 可选回调 fn(current, total, message)

    Returns:
        dict: image_array, bounds, shape, scale, embedding_image (base64)
    """
    try:
        logger.info("Downloading 64-band embedding imagery from GEE...")
        gee_result = fetch_embedding_imagery(geojson, year, progress_callback)
        image_array = gee_result['image_array']
        bounds = gee_result['bounds']
        shape = gee_result['shape']
        scale = gee_result['scale']

        logger.info(f"Embedding shape: {shape}")
        logger.info("Generating embedding RGB preview...")
        emb_png = embedding_to_rgb(image_array)
        b64_emb = base64.b64encode(emb_png).decode('utf-8')

        return {
            'status': 'success',
            'image_array': image_array,
            'bounds': bounds,
            'shape': shape,
            'scale': scale,
            'embedding_image': b64_emb,
            'message': f'影像下载成功: {shape[1]}×{shape[2]}像元, 64波段'
        }
    except Exception as e:
        logger.error(f"Download imagery failed: {e}", exc_info=True)
        return {
            'status': 'error',
            'message': str(e),
            'image_array': None,
            'embedding_image': None,
            'bounds': None,
            'shape': None,
            'scale': None
        }


def predict_from_array(image_array: np.ndarray, bounds: Dict, scale: float,
                      threshold: Optional[float] = None) -> Dict:
    """
    对已下载的影像数组执行推理 + 热力图可视化 + 统计 (不下载GEE数据)

    Args:
        image_array: (C, H, W) numpy数组
        bounds: {'west','south','east','north'} 边界
        scale: 像元分辨率 (米)
        threshold: 概率阈值 (默认用配置值，仅用于统计)

    Returns:
        dict: prediction_image(热力图), prob_map, bounds, stats
    """
    if threshold is None:
        threshold = _get_config().PROBABILITY_THRESHOLD

    logger.info("Running model inference on downloaded imagery...")
    model = get_model()
    m = _lazy_model()
    prob_map = m.run_inference(model, image_array)

    # 初始预测返回热力图 (展示完整概率分布)
    png_bytes = prob_map_to_heatmap(prob_map)
    b64_image = base64.b64encode(png_bytes).decode('utf-8')

    stats = _calc_stats(prob_map, threshold, scale)

    logger.info(
        f"Inference done: prob range [{prob_map.min():.4f}, {prob_map.max():.4f}], "
        f"mean={prob_map.mean():.4f}, rice@{threshold}={stats['rice_ratio']:.2%}"
    )

    return {
        'prediction_image': b64_image,
        'prob_map': prob_map,
        'bounds': bounds,
        'stats': stats,
        'message': f'预测完成: 概率范围 [{prob_map.min():.2f}, {prob_map.max():.2f}], '
                   f'阈值 {threshold} 下水稻面积 {stats["rice_area_km2"]} km²'
    }


def threshold_from_prob_map(prob_map: np.ndarray, bounds: Dict, scale: float,
                            threshold: float, mode: str = 'binary') -> Dict:
    """
    基于已缓存的 prob_map + 新阈值，重新生成可视化 + 统计 (无需重新推理)

    Args:
        prob_map: (H, W) 概率图
        bounds: 边界
        scale: 像元分辨率 (米)
        threshold: 新的概率阈值
        mode: 'binary' 返回二元分类图, 'heatmap' 返回热力图

    Returns:
        dict: prediction_image, bounds, stats
    """
    if mode == 'heatmap':
        png_bytes = prob_map_to_heatmap(prob_map)
    else:
        png_bytes = prob_map_to_binary(prob_map, threshold)
    b64_image = base64.b64encode(png_bytes).decode('utf-8')

    stats = _calc_stats(prob_map, threshold, scale)

    return {
        'prediction_image': b64_image,
        'bounds': bounds,
        'stats': stats,
        'message': f'阈值 {threshold}: 水稻面积 {stats["rice_area_km2"]} km² ({stats["rice_ratio"]:.1%})'
    }


def _calc_stats(prob_map: np.ndarray, threshold: float, scale: float) -> Dict:
    """计算水稻统计信息"""
    rice_pixels = int((prob_map >= threshold).sum())
    total_pixels = int(prob_map.size)
    rice_ratio = rice_pixels / total_pixels if total_pixels > 0 else 0
    pixel_area_m2 = scale ** 2
    rice_area_km2 = (rice_pixels * pixel_area_m2) / 1e6

    return {
        'rice_pixels': rice_pixels,
        'total_pixels': total_pixels,
        'rice_ratio': round(rice_ratio, 4),
        'rice_area_km2': round(rice_area_km2, 2),
        'mean_probability': round(float(prob_map.mean()), 4),
        'max_probability': round(float(prob_map.max()), 4),
        'min_probability': round(float(prob_map.min()), 4),
    }


def predict_rice(geojson: Dict, year: int = 2024) -> Dict:
    """
    完整的水稻预测流程: GEE数据获取 -> Embedding可视化 -> 模型推理 -> 结果可视化

    注意: 此端点下载64波段与推理耦合，较慢。推荐使用 download_imagery + predict_from_array 分步执行。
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

        # 3. 推理 + 可视化 + 统计 (复用 predict_from_array)
        logger.info("Step 3: Running model inference...")
        pred_result = predict_from_array(image_array, bounds, gee_result['scale'])

        result = {
            'status': 'success',
            'prediction_image': pred_result['prediction_image'],
            'embedding_image': b64_emb,
            'bounds': bounds,
            'shape': list(shape),
            'stats': pred_result['stats'],
            'message': pred_result['message']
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
