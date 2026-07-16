"""
GEE 训练数据生成模块
负责光学影像合成 + TriMask-RVW 伪标签生成 + Satellite Embedding 下载

流程:
  1. 加载多源光学影像 → 统一波段名 → 去云 → 中值合成
  2. CIE xy 色度空间 → 三次曲线 + NDVI/NDWI → 三类伪标签 (0/1/2)
  3. 下载 Satellite Embedding V1 (64波段)
  4. 导出为对齐数组，供后续切 patch 使用

参考: py_code.txt (TriMask-RVW + AP-UDL) + js代码.txt (GEE JS实现)
"""
import io
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple

import ee

from model.config import InferenceConfig

logger = logging.getLogger(__name__)

# ==================== 波段名映射表 ====================

# 卫星源 → 统一波段名的映射
# 统一名: BLUE, GREEN, RED, NIR, SWIR1, SWIR2
BAND_MAPS = {
    'LANDSAT_8': {
        'collection': 'LANDSAT/LC08/C02/T1_L2',
        'bands': {
            'BLUE': 'SR_B2', 'GREEN': 'SR_B3', 'RED': 'SR_B4',
            'NIR': 'SR_B5', 'SWIR1': 'SR_B6', 'SWIR2': 'SR_B7'
        },
        'scale_factor': 0.0000275,  # 乘
        'scale_offset': -0.2,        # 加
        'qa_band': 'QA_PIXEL',
    },
    'LANDSAT_9': {
        'collection': 'LANDSAT/LC09/C02/T1_L2',
        'bands': {
            'BLUE': 'SR_B2', 'GREEN': 'SR_B3', 'RED': 'SR_B4',
            'NIR': 'SR_B5', 'SWIR1': 'SR_B6', 'SWIR2': 'SR_B7'
        },
        'scale_factor': 0.0000275,
        'scale_offset': -0.2,
        'qa_band': 'QA_PIXEL',
    },
    'SENTINEL_2': {
        'collection': 'COPERNICUS/S2_HARMONIZED',
        'bands': {
            'BLUE': 'B2', 'GREEN': 'B3', 'RED': 'B4',
            'NIR': 'B8', 'SWIR1': 'B11', 'SWIR2': 'B12'
        },
        'scale_factor': 0.0001,     # S2_HARMONIZED 是反射率×10000
        'scale_offset': 0.0,
        'qa_band': 'QA60',          # 云掩膜波段
    },
    'HLSS30': {
        'collection': 'NASA/HLS/HLSS30/v002',
        'bands': {
            'BLUE': 'B02', 'GREEN': 'B03', 'RED': 'B04',
            'NIR': 'B8A', 'SWIR1': 'B11', 'SWIR2': 'B12'
        },
        'scale_factor': 0.0001,
        'scale_offset': 0.0,
        'qa_band': 'Fmask',         # HLS 质量波段
    },
}

# 方便前端选择的源列表
AVAILABLE_SOURCES = ['LANDSAT_8', 'LANDSAT_9', 'SENTINEL_2', 'HLSS30']


def _load_optical_collection(
    roi: ee.Geometry,
    date_start: str,
    date_end: str,
    sources: List[str],
    cloud_cover_max: int = 70,
) -> ee.Image:
    """
    加载并合成多源光学影像

    Args:
        roi: GEE Geometry
        date_start: 起始日期 'YYYY-MM-DD'
        date_end: 结束日期 'YYYY-MM-DD'
        sources: 卫星源列表 ['SENTINEL_2', 'LANDSAT_8', ...]
        cloud_cover_max: 最大云量百分比 (Landsat用)

    Returns:
        ee.Image: 合成后的影像，含统一波段名 (BLUE/GREEN/RED/NIR/SWIR1/SWIR2)
                  以及 NDVI、NDWI、CIE_x、CIE_y
    """
    if not sources:
        raise ValueError("至少需要选择一个卫星源")

    merged_images = []

    for source in sources:
        source_cfg = BAND_MAPS.get(source)
        if source_cfg is None:
            logger.warning(f"Unknown source: {source}, skipping")
            continue

        collection_id = source_cfg['collection']
        band_map = source_cfg['bands']
        scale_factor = source_cfg['scale_factor']
        scale_offset = source_cfg['scale_offset']

        col = (ee.ImageCollection(collection_id)
               .filterDate(date_start, date_end)
               .filterBounds(roi))

        # 云量过滤 (Landsat 支持 CLOUD_COVER)
        if source.startswith('LANDSAT'):
            col = col.filter(ee.Filter.lt('CLOUD_COVER', cloud_cover_max))

        if col.size().getInfo() == 0:
            logger.warning(f"No images found for {source} in {date_start}~{date_end}")
            continue

        # 去云 + 缩放
        def _preprocess(img):
            # 缩放反射率到 0-1
            optical = img.select(list(band_map.values()))
            optical = optical.multiply(scale_factor).add(scale_offset)

            # 云掩膜
            if source.startswith('LANDSAT'):
                # Landsat: QA_PIXEL bit 3=cloud, bit 4=cloud shadow
                qa = img.select(source_cfg['qa_band'])
                cloud_mask = (qa.bitwiseAnd(1 << 3).eq(0)
                              .And(qa.bitwiseAnd(1 << 4).eq(0)))
            elif source == 'SENTINEL_2':
                qa = img.select(source_cfg['qa_band'])
                cloud_mask = qa.bitwiseAnd(1 << 10).eq(0)  # Opaque clouds
            else:
                cloud_mask = ee.Image(1).byte()  # 全有效

            # 重命名为统一名
            renamed = optical.select(list(band_map.values()), list(band_map.keys()))
            return renamed.updateMask(cloud_mask).copyProperties(img, ['system:time_start'])

        processed = col.map(_preprocess)
        merged_images.append(processed)

    if not merged_images:
        raise RuntimeError(
            f"在 {date_start}~{date_end} 内未找到可用光学影像 "
            f"(源: {sources}, ROI: {roi.getInfo()['type']})"
        )

    # 合并所有源的影像集合并中值合成
    all_col = merged_images[0]
    for col in merged_images[1:]:
        all_col = all_col.merge(col)

    composite = all_col.median().clip(roi)

    # SR_B6 优选 (Landsat特有): 如果同时有 LC08 和 LC09，选 SR_B6 较小的
    # 这里简单取中值即可（用户可手动调日期范围来找合适影像）

    logger.info(f"Optical composite created: {len(merged_images)} source(s), "
                f"total {all_col.size().getInfo()} images")

    return composite


def _to_cie_xy(image: ee.Image) -> ee.Image:
    """
    将影像从 RGB → CIE xy 色度空间

    R=SWIR1, G=NIR, B=Red (TriMask-RVW 的映射)
    参考 js代码.txt 第61-74行
    """
    R = image.select('SWIR1')  # Landsat SR_B6 / Sentinel B11
    G = image.select('NIR')    # Landsat SR_B5 / Sentinel B8
    B = image.select('RED')    # Landsat SR_B4 / Sentinel B4

    X = R.multiply(2.7689).add(G.multiply(1.7517)).add(B.multiply(1.1302))
    Y = R.multiply(1.0000).add(G.multiply(4.5907)).add(B.multiply(0.0601))
    Z = G.multiply(0.0565).add(B.multiply(5.5943))

    total = X.add(Y).add(Z)
    x = X.divide(total).rename('CIE_x')
    y = Y.divide(total).rename('CIE_y')

    return image.addBands([x, y])


def _compute_vegetation_indices(image: ee.Image) -> ee.Image:
    """计算 NDVI 和 NDWI"""
    red = image.select('RED')
    nir = image.select('NIR')
    green = image.select('GREEN')

    ndvi = nir.subtract(red).divide(nir.add(red)).rename('NDVI')
    ndwi = green.subtract(nir).divide(green.add(nir)).rename('NDWI')

    return image.addBands([ndvi, ndwi])


def generate_tri_mask_rvw(
    composite: ee.Image,
) -> ee.Image:
    """
    基于 TriMask-RVW 算法生成三类伪标签

    标签:
      0 = 非水稻 (Non-rice)
      1 = 水稻 (Rice)
      2 = 不确定 (Uncertain, 训练时忽略)

    参考 js代码.txt 第80-146行
    """
    cie_x = composite.select('CIE_x')
    cie_y = composite.select('CIE_y')
    ndvi = composite.select('NDVI')
    ndwi = composite.select('NDWI')

    # ---- 3.1 三次曲线决策下界 ----
    y_lower = (cie_x.pow(3).multiply(282.82119)
               .subtract(cie_x.pow(2).multiply(227.05549))
               .add(cie_x.multiply(60.62184))
               .subtract(5.03751)
               .rename('y_lower'))

    # ---- 3.2 三层边界 ----
    xMinBase = 0.235
    xMaxBase = 0.346
    xRange = xMaxBase - xMinBase

    tightenRatio = 0.10
    xMinTight = xMinBase + xRange * tightenRatio
    xMaxTight = xMaxBase - xRange * tightenRatio
    yLowerTight = y_lower.multiply(1 + tightenRatio)

    relaxRatio = 0.15
    xMinRelax = xMinBase - xRange * relaxRatio
    xMaxRelax = xMaxBase + xRange * relaxRatio
    yLowerRelax = y_lower.multiply(1 - relaxRatio)

    # Region A: 内边界 → 高置信水稻候选
    regionA = (cie_x.gte(xMinTight)
               .And(cie_x.lte(xMaxTight))
               .And(cie_y.gte(yLowerTight)))

    # Region B: 外边界 → 中间缓冲带
    regionB = (cie_x.gte(xMinRelax)
               .And(cie_x.lte(xMaxRelax))
               .And(cie_y.gte(yLowerRelax))
               .And(regionA.Not()))

    # ---- 3.3 生理-水文约束 ----
    physioConstraint = ndvi.gt(0.00).And(ndvi.lt(0.40))
    hydroConstraint = ndwi.gt(-0.38).And(ndwi.lt(-0.05))
    bothConstraints = physioConstraint.And(hydroConstraint)
    singleConstraint = physioConstraint.Or(hydroConstraint)

    # ---- 3.4 三类伪标签 ----
    triMask = ee.Image(0).byte().rename('TriMask_RVW')

    # 水稻: A区双约束 或 B区双约束
    riceMask = regionA.And(bothConstraints).Or(regionB.And(bothConstraints))

    # 不确定: A区未全满足 或 B区部分满足
    uncertainMask = (regionA.And(bothConstraints.Not())
                     .Or(regionB.And(singleConstraint).And(bothConstraints.Not())))

    triMask = triMask.where(riceMask, 1).where(uncertainMask, 2)

    logger.info("TriMask-RVW pseudo-label generated")
    return triMask


def _compute_pseudo_label_stats(
    label_image: ee.Image,
    roi: ee.Geometry,
    scale: int = 30,
) -> Dict:
    """统计三类像元数量"""
    stats = {}
    for cls, name in [(0, 'non_rice'), (1, 'rice'), (2, 'uncertain')]:
        count = (label_image.eq(cls)
                 .reduceRegion(
                     reducer=ee.Reducer.sum(),
                     geometry=roi,
                     scale=scale,
                     maxPixels=1e10,
                 ).getInfo())
        stats[name] = count.get('TriMask_RVW', 0) if count else 0

    total = stats['non_rice'] + stats['rice'] + stats['uncertain']
    stats['total'] = total
    if total > 0:
        stats['rice_pct'] = round(stats['rice'] / total * 100, 2)
        stats['uncertain_pct'] = round(stats['uncertain'] / total * 100, 2)
        stats['non_rice_pct'] = round(stats['non_rice'] / total * 100, 2)
    return stats


def download_region_raw(
    image: ee.Image,
    bounds: Dict[str, float],
    scale_deg: float = InferenceConfig.PATCH_PIXEL_DEG,
    band_ids: Optional[List[str]] = None,
    dtype: str = 'float32',
    max_pixels_per_dim: int = 2048,
) -> np.ndarray:
    """
    从 GEE 按区域完整下载影像 (自动分 tile 拼接)

    Args:
        image: GEE Image 对象
        bounds: {'west', 'south', 'east', 'north'}
        scale_deg: 像素分辨率 (度)
        band_ids: 波段名列表 (None 则取全部)
        dtype: numpy 数据类型 ('float32' | 'uint8' | ...)
        max_pixels_per_dim: 单次 computePixels 最大像素数/维度

    Returns:
        numpy 数组 (C, H, W) 或 (H, W) 单波段
    """
    west, south = bounds['west'], bounds['south']
    east, north = bounds['east'], bounds['north']

    total_width = max(1, int(round((east - west) / scale_deg)))
    total_height = max(1, int(round((north - south) / scale_deg)))

    logger.info(f"Download region: {total_width}x{total_height} pixels "
                f"({east-west:.4f}° x {north-south:.4f}°)")

    # 自动分 tile
    tile_rows = max(1, int(np.ceil(total_height / max_pixels_per_dim)))
    tile_cols = max(1, int(np.ceil(total_width / max_pixels_per_dim)))
    tile_h = int(np.ceil(total_height / tile_rows))
    tile_w = int(np.ceil(total_width / tile_cols))

    if band_ids is None:
        band_ids = image.bandNames().getInfo()

    n_bands = len(band_ids)
    full_array = np.full((n_bands, total_height, total_width),
                         np.nan, dtype=np.float32 if dtype == 'float32' else np.uint8)

    for tr in range(tile_rows):
        for tc in range(tile_cols):
            y_start = tr * tile_h
            x_start = tc * tile_w
            y_end = min(y_start + tile_h, total_height)
            x_end = min(x_start + tile_w, total_width)
            th = y_end - y_start
            tw = x_end - x_start

            tile_west = west + x_start * scale_deg
            tile_north = north - y_start * scale_deg

            grid = {
                'affineTransform': {
                    'scaleX': scale_deg,
                    'translateX': tile_west,
                    'scaleY': -scale_deg,
                    'translateY': tile_north,
                    'shearX': 0, 'shearY': 0
                },
                'dimensions': {'width': tw, 'height': th},
                'crsCode': 'EPSG:4326'
            }

            logger.debug(f"  Tile [{tr},{tc}]: {tw}x{th} @ ({tile_west:.4f},{tile_north:.4f})")

            try:
                pixel_data = ee.data.computePixels({
                    'expression': image,
                    'fileFormat': 'NPY',
                    'grid': grid,
                    'bandIds': band_ids,
                })
            except Exception as e:
                logger.error(f"  Tile [{tr},{tc}] download failed: {e}")
                continue

            arr = np.load(io.BytesIO(pixel_data))

            # 结构化数组处理
            if arr.dtype.names is not None:
                arr_field_names = list(arr.dtype.names)
                logger.info(f"  Tile [{tr},{tc}] NPY fields ({len(arr_field_names)}): "
                            f"{arr_field_names[:5]}...{arr_field_names[-5:] if len(arr_field_names)>5 else ''}")
                # (H, W) 每字段一个波段 → (C, H, W)
                missing = set(band_ids) - set(arr.dtype.names)
                if missing:
                    logger.warning(f"  Tile [{tr},{tc}] missing bands ({len(missing)}): "
                                   f"{list(missing)[:10]}...")
                    # 兼容: 如果字段名不匹配，回退到按位置索引
                    if len(arr.dtype.names) >= n_bands:
                        logger.info(f"  Tile [{tr},{tc}] fallback to positional indexing")
                        tile_data = np.stack(
                            [arr[field].astype(np.float32 if dtype == 'float32' else np.uint8)
                             for field in arr.dtype.names[:n_bands]],
                            axis=0
                        )
                    else:
                        logger.error(f"  Tile [{tr},{tc}] not enough bands: "
                                     f"got {len(arr.dtype.names)}, need {n_bands}")
                        continue
                else:
                    tile_data = np.stack(
                        [arr[name].astype(np.float32 if dtype == 'float32' else np.uint8)
                         for name in band_ids if name in arr.dtype.names],
                        axis=0
                    )
            else:
                tile_data = arr.astype(np.float32 if dtype == 'float32' else np.uint8)
                if tile_data.ndim == 3 and tile_data.shape[-1] == n_bands:
                    tile_data = np.transpose(tile_data, (2, 0, 1))
                elif tile_data.ndim == 2:
                    tile_data = tile_data[np.newaxis, :, :]
                logger.info(f"  Tile [{tr},{tc}] plain array: shape={arr.shape}, "
                            f"ndim={arr.ndim}")

            # 放入大图
            full_array[:, y_start:y_end, x_start:x_end] = tile_data

    # 单波段 → squeeze
    if n_bands == 1 and full_array.ndim == 3:
        full_array = full_array[0]

    logger.info(f"Region downloaded: shape={full_array.shape}")
    return full_array


def generate_pseudo_label_rgb(label_array: np.ndarray) -> np.ndarray:
    """
    将三类伪标签转为 RGB 预览图

    Args:
        label_array: (H, W) uint8, 值 0/1/2

    Returns:
        (3, H, W) uint8 RGB
    """
    colors = {
        0: [158, 158, 158],  # 灰色 = 非水稻
        1: [46, 125, 50],     # 绿色 = 水稻
        2: [251, 192, 45],    # 黄色 = 不确定
    }
    h, w = label_array.shape
    rgb = np.zeros((3, h, w), dtype=np.uint8)
    for cls, color in colors.items():
        mask = label_array == cls
        for c in range(3):
            rgb[c][mask] = color[c]
    return rgb
