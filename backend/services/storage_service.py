"""
预测结果存储服务
将分类后的预测结果以 GeoTIFF (uint8) + SQLite 元数据形式持久化

分类定义:
  0 = 未预测 (embedding 全零/无数据区域, 同时作为 nodata)
  1 = 非水稻 (prob < threshold)
  2 = 水稻     (prob >= threshold)

存储结构:
  storage/
  ├── predictions.db          (SQLite 元数据)
  └── prediction_{id}.tif     (分类栅格 GeoTIFF)

同年份可存多条记录，每条对应一个独立 ROI。
单条记录可导出为 GeoTIFF 下载。
"""
import os
import uuid
import sqlite3
import logging
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime

logger = logging.getLogger(__name__)

CLASS_UNPREDICTED = 0
CLASS_NON_RICE = 1
CLASS_RICE = 2


def _generate_name(year: int, bounds: Dict) -> str:
    """根据年份和边界中心自动生成名称"""
    center_lat = (bounds['north'] + bounds['south']) / 2
    center_lon = (bounds['east'] + bounds['west']) / 2
    lat_str = f"{abs(center_lat):.1f}°{'N' if center_lat >= 0 else 'S'}"
    lon_str = f"{abs(center_lon):.1f}°{'E' if center_lon >= 0 else 'W'}"
    return f"{year} {lat_str},{lon_str}"


class StorageService:
    """预测结果存储管理器"""

    def __init__(self, storage_dir: str = None):
        if storage_dir is None:
            backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            storage_dir = os.path.join(backend_dir, 'storage')
        self.storage_dir = storage_dir
        self.db_path = os.path.join(storage_dir, 'predictions.db')
        os.makedirs(storage_dir, exist_ok=True)
        self._init_db()
        logger.info(f"StorageService initialized: {self.storage_dir}")

    def _init_db(self):
        """初始化 SQLite 数据库 (含 schema 迁移)"""
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id TEXT PRIMARY KEY,
                year INTEGER NOT NULL,
                name TEXT,
                threshold REAL NOT NULL,
                west REAL NOT NULL,
                south REAL NOT NULL,
                east REAL NOT NULL,
                north REAL NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                scale REAL NOT NULL,
                rice_pixels INTEGER NOT NULL,
                total_pixels INTEGER NOT NULL,
                rice_ratio REAL NOT NULL,
                rice_area_km2 REAL NOT NULL,
                file_path TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        # 迁移: 如果存在旧版 UNIQUE(year) 约束，重建表
        cols = [r[1] for r in conn.execute("PRAGMA table_info(predictions)").fetchall()]
        if 'name' not in cols:
            conn.execute("ALTER TABLE predictions ADD COLUMN name TEXT")
            logger.info("Migrated: added 'name' column")
        if 'owner' not in cols:
            conn.execute("ALTER TABLE predictions ADD COLUMN owner TEXT")
            logger.info("Migrated: added 'owner' column (历史记录无归属用户，不展示给任何账号)")

        # 检查是否有 UNIQUE(year) 约束 (旧版)
        sql_schema = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='predictions'").fetchone()
        if sql_schema and 'UNIQUE(year)' in sql_schema[0]:
            conn.executescript("""
                CREATE TABLE predictions_new (
                    id TEXT PRIMARY KEY,
                    year INTEGER NOT NULL,
                    name TEXT,
                    threshold REAL NOT NULL,
                    west REAL NOT NULL,
                    south REAL NOT NULL,
                    east REAL NOT NULL,
                    north REAL NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    scale REAL NOT NULL,
                    rice_pixels INTEGER NOT NULL,
                    total_pixels INTEGER NOT NULL,
                    rice_ratio REAL NOT NULL,
                    rice_area_km2 REAL NOT NULL,
                    file_path TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                INSERT OR IGNORE INTO predictions_new
                SELECT id, year, NULL, threshold, west, south, east, north,
                       width, height, scale, rice_pixels, total_pixels,
                       rice_ratio, rice_area_km2, file_path, created_at
                FROM predictions;
                DROP TABLE predictions;
                ALTER TABLE predictions_new RENAME TO predictions;
            """)
            logger.info("Migrated: removed UNIQUE(year) constraint")

        conn.execute("CREATE INDEX IF NOT EXISTS idx_year ON predictions(year)")
        conn.commit()
        conn.close()

    def save_prediction(
        self,
        prob_map: np.ndarray,
        valid_mask: np.ndarray,
        bounds: Dict,
        scale: float,
        year: int,
        threshold: float,
        name: Optional[str] = None,
        owner: Optional[str] = None,
    ) -> Dict:
        """
        保存预测结果为分类 GeoTIFF + SQLite 记录
        同年份可存多条，每条对应独立 ROI。
        owner: 记录归属用户名 (用于数据隔离)
        """
        import rasterio
        from rasterio.transform import from_bounds

        h, w = prob_map.shape

        classified = np.full((h, w), CLASS_UNPREDICTED, dtype=np.uint8)
        classified[valid_mask & (prob_map < threshold)] = CLASS_NON_RICE
        classified[valid_mask & (prob_map >= threshold)] = CLASS_RICE

        rice_pixels = int((classified == CLASS_RICE).sum())
        total_valid = int(valid_mask.sum())
        rice_ratio = rice_pixels / total_valid if total_valid > 0 else 0
        pixel_area_m2 = scale ** 2
        rice_area_km2 = (rice_pixels * pixel_area_m2) / 1e6

        pred_id = uuid.uuid4().hex[:12]
        file_path = os.path.join(self.storage_dir, f'prediction_{pred_id}.tif')

        if name is None:
            name = _generate_name(year, bounds)

        transform = from_bounds(
            bounds['west'], bounds['south'],
            bounds['east'], bounds['north'],
            w, h
        )
        profile = {
            'driver': 'GTiff', 'width': w, 'height': h,
            'count': 1, 'dtype': 'uint8', 'crs': 'EPSG:4326',
            'transform': transform, 'compress': 'lzw',
            'nodata': CLASS_UNPREDICTED,
        }

        with rasterio.open(file_path, 'w', **profile) as dst:
            dst.write(classified, 1)

        file_size_kb = os.path.getsize(file_path) / 1024

        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            INSERT INTO predictions
            (id, year, name, threshold, west, south, east, north,
             width, height, scale, rice_pixels, total_pixels,
             rice_ratio, rice_area_km2, file_path, created_at, owner)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            pred_id, year, name, threshold,
            bounds['west'], bounds['south'], bounds['east'], bounds['north'],
            w, h, scale, rice_pixels, total_valid,
            round(rice_ratio, 4), round(rice_area_km2, 2),
            file_path, datetime.now().isoformat(), owner
        ))
        conn.commit()
        conn.close()

        logger.info(f"Prediction saved: {name} (id={pred_id}, rice={rice_pixels}/{total_valid})")
        return {
            'id': pred_id, 'year': year, 'name': name,
            'threshold': threshold, 'bounds': bounds,
            'width': w, 'height': h, 'scale': scale,
            'rice_pixels': rice_pixels, 'total_pixels': total_valid,
            'rice_ratio': round(rice_ratio, 4),
            'rice_area_km2': round(rice_area_km2, 2),
            'file_size_kb': round(file_size_kb, 1),
        }

    def list_predictions(self, year: Optional[int] = None,
                         owner: Optional[str] = None) -> List[Dict]:
        """列出已存储的预测结果，可按年份/归属用户筛选"""
        conn = sqlite3.connect(self.db_path)
        where, params = [], []
        if year:
            where.append("year = ?")
            params.append(year)
        if owner is not None:
            where.append("owner = ?")
            params.append(owner)
        sql = """
            SELECT id, year, name, threshold, west, south, east, north,
                   width, height, scale, rice_pixels, total_pixels,
                   rice_ratio, rice_area_km2, created_at
            FROM predictions
        """
        if where:
            sql += " WHERE " + " AND ".join(where)
        if year:
            sql += " ORDER BY created_at DESC"
        else:
            sql += " ORDER BY year DESC, created_at DESC"
        rows = conn.execute(sql, params).fetchall()
        conn.close()

        return [
            {
                'id': r[0], 'year': r[1], 'name': r[2] or _generate_name(r[1], {
                    'west': r[4], 'south': r[5], 'east': r[6], 'north': r[7]
                }),
                'threshold': r[3],
                'bounds': {'west': r[4], 'south': r[5], 'east': r[6], 'north': r[7]},
                'width': r[8], 'height': r[9], 'scale': r[10],
                'rice_pixels': r[11], 'total_pixels': r[12],
                'rice_ratio': r[13], 'rice_area_km2': r[14],
                'created_at': r[15],
            }
            for r in rows
        ]

    def get_prediction_overlay(self, pred_id: str,
                               owner: Optional[str] = None) -> Optional[Dict]:
        """加载已存储的预测结果，转为 RGBA PNG 叠加图"""
        import base64
        import io
        from PIL import Image
        import rasterio

        conn = sqlite3.connect(self.db_path)
        sql = (
            "SELECT year, name, threshold, west, south, east, north, "
            "width, height, scale, rice_pixels, total_pixels, "
            "rice_ratio, rice_area_km2, file_path "
            "FROM predictions WHERE id = ?"
        )
        params = [pred_id]
        if owner is not None:
            sql += " AND owner = ?"
            params.append(owner)
        row = conn.execute(sql, params).fetchone()
        conn.close()

        if not row:
            return None

        (year, name, threshold, west, south, east, north,
         width, height, scale, rice_pixels, total_pixels,
         rice_ratio, rice_area_km2, file_path) = row

        if not os.path.exists(file_path):
            return None

        with rasterio.open(file_path) as src:
            classified = src.read(1)

        h, w = classified.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[classified == CLASS_RICE] = [46, 125, 50, 200]
        rgba[classified == CLASS_NON_RICE] = [0, 0, 0, 0]
        rgba[classified == CLASS_UNPREDICTED] = [128, 128, 128, 100]

        img = Image.fromarray(rgba, 'RGBA')
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        b64_image = base64.b64encode(buf.getvalue()).decode('utf-8')

        return {
            'id': pred_id, 'year': year,
            'name': name or _generate_name(year, {'west': west, 'south': south, 'east': east, 'north': north}),
            'threshold': threshold,
            'image': b64_image,
            'bounds': {'west': west, 'south': south, 'east': east, 'north': north},
            'stats': {
                'rice_pixels': rice_pixels, 'total_pixels': total_pixels,
                'rice_ratio': rice_ratio, 'rice_area_km2': rice_area_km2,
            }
        }

    def get_prediction_file(self, pred_id: str,
                            owner: Optional[str] = None) -> Optional[str]:
        """返回已存储预测的 GeoTIFF 文件路径，用于直接下载"""
        conn = sqlite3.connect(self.db_path)
        sql = "SELECT name, file_path FROM predictions WHERE id = ?"
        params = [pred_id]
        if owner is not None:
            sql += " AND owner = ?"
            params.append(owner)
        row = conn.execute(sql, params).fetchone()
        conn.close()

        if not row:
            return None

        name, file_path = row
        if not os.path.exists(file_path):
            return None

        return file_path

    def rename_prediction(self, pred_id: str, name: str,
                          owner: Optional[str] = None) -> bool:
        """重命名预测记录"""
        conn = sqlite3.connect(self.db_path)
        sql = "UPDATE predictions SET name = ? WHERE id = ?"
        params = [name, pred_id]
        if owner is not None:
            sql += " AND owner = ?"
            params.append(owner)
        cur = conn.execute(sql, params)
        conn.commit()
        conn.close()
        return cur.rowcount > 0

    def delete_prediction(self, pred_id: str,
                          owner: Optional[str] = None) -> bool:
        """删除已存储的预测结果"""
        conn = sqlite3.connect(self.db_path)
        sql = "SELECT file_path FROM predictions WHERE id = ?"
        params = [pred_id]
        if owner is not None:
            sql += " AND owner = ?"
            params.append(owner)
        row = conn.execute(sql, params).fetchone()
        if not row:
            conn.close()
            return False

        file_path = row[0]
        if os.path.exists(file_path):
            os.remove(file_path)

        conn.execute("DELETE FROM predictions WHERE id = ?", (pred_id,))
        conn.commit()
        conn.close()

        logger.info(f"Prediction deleted: {pred_id}")
        return True

    def get_stats(self) -> Dict:
        """获取存储统计"""
        conn = sqlite3.connect(self.db_path)
        total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        years = conn.execute(
            "SELECT year, COUNT(*) FROM predictions GROUP BY year ORDER BY year"
        ).fetchall()
        conn.close()

        return {
            'total_predictions': total,
            'years': [{'year': y[0], 'count': y[1]} for y in years],
        }
