"""
Patch缓存服务模块
管理GEE Satellite Embedding数据的本地缓存

核心概念:
- 将世界划分为256×256像素(30m, EPSG:4326)的patch网格
- 每个patch以GeoTIFF格式存储，含64个波段
- SQLite管理元数据（patch_id, 边界, 年份, 文件路径, 下载时间）
- 用户ROI → 计算覆盖的patches → 查缓存 → 缺失则从GEE下载
"""
import os
import math
import sqlite3
import logging
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

# 懒加载 InferenceConfig (避免模块导入时触发 torch 加载)
class __LazyIC:
    def __getattr__(self, name):
        from model.config import InferenceConfig as _ic
        return getattr(_ic, name)
InferenceConfig = __LazyIC()

logger = logging.getLogger(__name__)


@dataclass
class PatchInfo:
    """单个patch的元数据信息"""
    patch_id: str          # 唯一标识: f"{col}_{row}_{year}"
    col: int               # 网格列号
    row: int               # 网格行号
    year: int              # 数据年份
    west: float            # 西边界(度)
    south: float           # 南边界(度)
    east: float            # 东边界(度)
    north: float           # 北边界(度)
    file_path: str         # GeoTIFF文件路径
    cached: bool           # 是否已缓存


class PatchGrid:
    """
    Patch网格系统: 将经纬度映射到256×256的patch网格

    网格定义:
    - 每个patch: 256像素 × 30m = 7.68km
    - 在EPSG:4326中: 256 × (30/111320) ≈ 0.069°
    - col = floor(lon / PATCH_DEG)
    - row = floor(lat / PATCH_DEG)
    """

    @staticmethod
    def lon_to_col(lon: float) -> int:
        """经度 → 网格列号"""
        return int(math.floor(lon / InferenceConfig.PATCH_DEG))

    @staticmethod
    def lat_to_row(lat: float) -> int:
        """纬度 → 网格行号"""
        return int(math.floor(lat / InferenceConfig.PATCH_DEG))

    @staticmethod
    def col_to_west(col: int) -> float:
        """列号 → 西边界经度"""
        return col * InferenceConfig.PATCH_DEG

    @staticmethod
    def row_to_south(row: int) -> float:
        """行号 → 南边界纬度"""
        return row * InferenceConfig.PATCH_DEG

    @staticmethod
    def patch_bounds(col: int, row: int) -> Tuple[float, float, float, float]:
        """
        计算patch的地理边界

        Returns:
            (west, south, east, north)
        """
        west = PatchGrid.col_to_west(col)
        south = PatchGrid.row_to_south(row)
        east = west + InferenceConfig.PATCH_DEG
        north = south + InferenceConfig.PATCH_DEG
        return (west, south, east, north)

    @staticmethod
    def get_roi_patches(west: float, south: float, east: float, north: float, year: int) -> List[PatchInfo]:
        """
        计算ROI覆盖的所有patches

        Args:
            west, south, east, north: ROI边界
            year: 数据年份

        Returns:
            List[PatchInfo]: 覆盖ROI的所有patch信息
        """
        col_start = PatchGrid.lon_to_col(west)
        col_end = PatchGrid.lon_to_col(east)
        row_start = PatchGrid.lat_to_row(south)
        row_end = PatchGrid.lat_to_row(north)

        patches = []
        for col in range(col_start, col_end + 1):
            for row in range(row_start, row_end + 1):
                p_west, p_south, p_east, p_north = PatchGrid.patch_bounds(col, row)
                patch_id = f"{col}_{row}_{year}"
                file_path = os.path.join(
                    InferenceConfig.PATCH_DIR,
                    f"patch_{patch_id}.tif"
                )
                patches.append(PatchInfo(
                    patch_id=patch_id,
                    col=col, row=row, year=year,
                    west=p_west, south=p_south,
                    east=p_east, north=p_north,
                    file_path=file_path,
                    cached=False  # 由PatchCache查询后设置
                ))

        return patches


class PatchCache:
    """
    Patch缓存管理器
    SQLite元数据 + GeoTIFF文件存储
    """

    def __init__(self):
        self.cache_dir = InferenceConfig.CACHE_DIR
        self.patch_dir = InferenceConfig.PATCH_DIR
        self.db_path = InferenceConfig.CACHE_DB

        # 确保目录存在
        os.makedirs(self.patch_dir, exist_ok=True)

        # 初始化数据库
        self._init_db()

    def _init_db(self):
        """初始化SQLite数据库"""
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS patches (
                patch_id TEXT PRIMARY KEY,
                col INTEGER NOT NULL,
                row INTEGER NOT NULL,
                year INTEGER NOT NULL,
                west REAL NOT NULL,
                south REAL NOT NULL,
                east REAL NOT NULL,
                north REAL NOT NULL,
                file_path TEXT NOT NULL,
                download_date TEXT NOT NULL,
                file_size_mb REAL,
                UNIQUE(col, row, year)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_col_row_year
            ON patches(col, row, year)
        """)
        conn.commit()
        conn.close()
        logger.info(f"Cache DB initialized: {self.db_path}")

    def _get_cached_ids(self, patch_ids: List[str]) -> set:
        """查询哪些patch已缓存"""
        if not patch_ids:
            return set()
        conn = sqlite3.connect(self.db_path)
        placeholders = ','.join(['?'] * len(patch_ids))
        rows = conn.execute(
            f"SELECT patch_id FROM patches WHERE patch_id IN ({placeholders})",
            patch_ids
        ).fetchall()
        conn.close()
        return {r[0] for r in rows}

    def check_patches(self, patches: List[PatchInfo]) -> Tuple[List[PatchInfo], List[PatchInfo]]:
        """
        检查哪些patches已缓存

        Returns:
            (cached_patches, missing_patches)
        """
        patch_ids = [p.patch_id for p in patches]
        cached_ids = self._get_cached_ids(patch_ids)

        cached, missing = [], []
        for p in patches:
            if p.patch_id in cached_ids and os.path.exists(p.file_path):
                p.cached = True
                cached.append(p)
            else:
                p.cached = False
                missing.append(p)

        logger.info(f"Cache check: {len(cached)} cached, {len(missing)} missing")
        return cached, missing

    def save_patch(self, patch: PatchInfo, image_array: np.ndarray):
        """
        将patch数据保存为GeoTIFF

        Args:
            patch: patch元数据
            image_array: numpy数组, shape=(64, 256, 256), float32
        """
        import rasterio
        from rasterio.transform import from_bounds

        # 确保目录存在
        os.makedirs(os.path.dirname(patch.file_path), exist_ok=True)

        # 计算仿射变换
        transform = from_bounds(
            patch.west, patch.south, patch.east, patch.north,
            InferenceConfig.PATCH_PIXELS, InferenceConfig.PATCH_PIXELS
        )

        profile = {
            'driver': 'GTiff',
            'width': InferenceConfig.PATCH_PIXELS,
            'height': InferenceConfig.PATCH_PIXELS,
            'count': InferenceConfig.EMBEDDING_BANDS,
            'dtype': 'float32',
            'crs': 'EPSG:4326',
            'transform': transform,
            'compress': 'lzw',
        }

        with rasterio.open(patch.file_path, 'w', **profile) as dst:
            dst.write(image_array.astype(np.float32))

        file_size_mb = os.path.getsize(patch.file_path) / (1024 * 1024)

        # 注册到SQLite
        conn = sqlite3.connect(self.db_path)
        from datetime import datetime
        conn.execute("""
            INSERT OR REPLACE INTO patches
            (patch_id, col, row, year, west, south, east, north,
             file_path, download_date, file_size_mb)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            patch.patch_id, patch.col, patch.row, patch.year,
            patch.west, patch.south, patch.east, patch.north,
            patch.file_path, datetime.now().isoformat(), file_size_mb
        ))
        conn.commit()
        conn.close()

        logger.info(f"Patch saved: {patch.patch_id} ({file_size_mb:.1f}MB)")

    def load_patch(self, patch: PatchInfo) -> np.ndarray:
        """
        从GeoTIFF读取patch数据

        Returns:
            numpy数组, shape=(64, 256, 256), float32
        """
        import rasterio

        with rasterio.open(patch.file_path) as src:
            data = src.read().astype(np.float32)

        return data

    def assemble_patches(
        self,
        patches: List[PatchInfo],
        roi_bounds: Tuple[float, float, float, float]
    ) -> Tuple[np.ndarray, Dict]:
        """
        将多个patches拼接为覆盖ROI的完整影像

        Args:
            patches: 所有已缓存的patches (需先调用check_patches)
            roi_bounds: (west, south, east, north)

        Returns:
            (roi_array, actual_bounds): 裁剪后的数组 和 实际地理边界
            roi_array: numpy数组, shape=(64, H, W), float32
            actual_bounds: {'west','south','east','north'} 裁剪后图像的真实地理边界
        """
        roi_west, roi_south, roi_east, roi_north = roi_bounds

        # 按row, col排序
        patches_sorted = sorted(patches, key=lambda p: (-p.row, p.col))

        # 获取网格范围
        cols = sorted(set(p.col for p in patches))
        rows = sorted(set(p.row for p in patches), reverse=True)  # 北→南

        n_bands = InferenceConfig.EMBEDDING_BANDS
        patch_px = InferenceConfig.PATCH_PIXELS

        # 拼接大图
        full_width = len(cols) * patch_px
        full_height = len(rows) * patch_px
        full_array = np.zeros((n_bands, full_height, full_width), dtype=np.float32)

        col_idx = {c: i for i, c in enumerate(cols)}
        row_idx = {r: i for i, r in enumerate(rows)}

        for patch in patches:
            if not patch.cached:
                continue
            data = self.load_patch(patch)
            ci = col_idx[patch.col]
            ri = row_idx[patch.row]
            full_array[:, ri*patch_px:(ri+1)*patch_px,
                          ci*patch_px:(ci+1)*patch_px] = data

        # 裁剪到ROI精确边界
        pixel_deg = InferenceConfig.PATCH_PIXEL_DEG
        col_start = cols[0]
        row_start = rows[0]  # 最北的row(最大值)

        # ROI在拼接图中的像素偏移
        left_px = int(round((roi_west - PatchGrid.col_to_west(col_start)) / pixel_deg))
        top_px = int(round((PatchGrid.row_to_south(row_start) + InferenceConfig.PATCH_DEG - roi_north) / pixel_deg))
        right_px = left_px + int(round((roi_east - roi_west) / pixel_deg))
        bottom_px = top_px + int(round((roi_north - roi_south) / pixel_deg))

        # 边界保护
        left_px = max(0, min(left_px, full_width - 1))
        top_px = max(0, min(top_px, full_height - 1))
        right_px = max(left_px + 1, min(right_px, full_width))
        bottom_px = max(top_px + 1, min(bottom_px, full_height))

        roi_array = full_array[:, top_px:bottom_px, left_px:right_px]

        # 计算裁剪后图像的实际地理边界 (与像素精确对齐，避免叠加位移)
        grid_west = PatchGrid.col_to_west(col_start)
        grid_north = PatchGrid.row_to_south(row_start) + InferenceConfig.PATCH_DEG
        actual_bounds = {
            'west': grid_west + left_px * pixel_deg,
            'east': grid_west + right_px * pixel_deg,
            'north': grid_north - top_px * pixel_deg,
            'south': grid_north - bottom_px * pixel_deg,
        }

        logger.info(f"Assembled {len(patches)} patches → ROI shape: {roi_array.shape}, "
                     f"bounds: ({actual_bounds['west']:.6f},{actual_bounds['south']:.6f} - "
                     f"{actual_bounds['east']:.6f},{actual_bounds['north']:.6f})")
        return roi_array, actual_bounds

    def get_stats(self) -> Dict:
        """获取缓存统计信息"""
        conn = sqlite3.connect(self.db_path)
        total = conn.execute("SELECT COUNT(*) FROM patches").fetchone()[0]
        total_size = conn.execute("SELECT COALESCE(SUM(file_size_mb), 0) FROM patches").fetchone()[0]

        # 按年份统计
        by_year = conn.execute(
            "SELECT year, COUNT(*) FROM patches GROUP BY year ORDER BY year"
        ).fetchall()

        conn.close()

        return {
            'total_patches': total,
            'total_size_mb': round(total_size, 1),
            'total_size_gb': round(total_size / 1024, 3),
            'by_year': [{'year': y, 'patches': c} for y, c in by_year],
            'cache_dir': self.cache_dir
        }

    def clear(self):
        """清空缓存"""
        import shutil
        if os.path.exists(self.patch_dir):
            shutil.rmtree(self.patch_dir)
            os.makedirs(self.patch_dir, exist_ok=True)

        conn = sqlite3.connect(self.db_path)
        conn.execute("DELETE FROM patches")
        conn.commit()
        conn.close()

        logger.info("Cache cleared")
