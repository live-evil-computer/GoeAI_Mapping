"""
FastAPI 后端主应用
提供两个核心API端点:
1. POST /api/fetch-imagery  - 从GEE获取Satellite Embedding数据
2. POST /api/predict        - 执行水稻预测 (GEE获取 + 模型推理 + 可视化)
"""
import os
import sys
import uuid
import logging
import tempfile
from typing import Dict, List, Optional, Any

# 加载 .env 环境变量 (必须在其他模块导入之前执行)
from dotenv import load_dotenv
load_dotenv()

from pydantic import BaseModel, Field

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse

# 将backend目录添加到path，确保模块导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from services.gee_service import fetch_embedding_imagery, initialize_gee
from services.prediction_service import predict_rice, get_model, fetch_embedding_preview
from services.cache_service import PatchCache

# ==================== 日志配置 ====================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(name)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger(__name__)

# ==================== FastAPI 应用 ====================
app = FastAPI(
    title="GeoAI Rice Mapping API",
    description="基于GEE Satellite Embedding + UNet的水稻遥感制图系统",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

# CORS配置 - 允许前端跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制为具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== 数据模型 (Pydantic) ====================
class GeoJSONGeometry(BaseModel):
    type: str = Field(..., description="几何类型: Polygon / Rectangle")
    coordinates: List[Any] = Field(..., description="坐标数组")


class FetchImageryRequest(BaseModel):
    geojson: GeoJSONGeometry = Field(..., description="ROI的GeoJSON几何对象")
    year: int = Field(2024, description="数据年份", ge=2018, le=2025)


class PredictRequest(BaseModel):
    geojson: GeoJSONGeometry = Field(..., description="ROI的GeoJSON几何对象")
    year: int = Field(2024, description="数据年份", ge=2018, le=2025)


class StatsResponse(BaseModel):
    rice_pixels: int
    total_pixels: int
    rice_ratio: float
    rice_area_km2: float
    mean_probability: float


class PredictResponse(BaseModel):
    status: str
    prediction_image: Optional[str] = None
    embedding_image: Optional[str] = None
    bounds: Optional[Dict[str, float]] = None
    shape: Optional[List[int]] = None
    stats: Optional[StatsResponse] = None
    message: str


class FetchImageryResponse(BaseModel):
    status: str
    shape: Optional[List[int]] = None
    bounds: Optional[Dict[str, float]] = None
    message: str


# ==================== 临时存储 (生产环境应使用GCS) ====================
_temp_storage: Dict[str, Dict] = {}


# ==================== API 端点 ====================

@app.on_event("startup")
async def startup_event():
    """应用启动时初始化GEE和模型"""
    logger.info("=== GeoAI Rice Mapping API Starting ===")
    try:
        initialize_gee()
        logger.info("GEE initialized successfully")
    except Exception as e:
        logger.warning(f"GEE initialization deferred: {e}")

    try:
        # 预加载模型
        get_model()
        logger.info("Model pre-loaded successfully")
    except Exception as e:
        logger.warning(f"Model pre-loading deferred: {e}")


@app.get("/api/health")
async def health_check():
    """健康检查端点"""
    return {
        "status": "healthy",
        "service": "GeoAI Rice Mapping API",
        "version": "1.0.0"
    }


@app.post("/api/fetch-imagery", response_model=FetchImageryResponse)
async def api_fetch_imagery(request: FetchImageryRequest):
    """
    API端点 1: GEE数据获取
    接收ROI坐标，从GEE获取Satellite Embedding V1影像数据
    """
    try:
        geojson_dict = {
            "type": request.geojson.type,
            "coordinates": request.geojson.coordinates
        }

        result = fetch_embedding_imagery(geojson_dict, request.year)

        # 存储到临时存储 (生产环境应使用GCS)
        task_id = str(uuid.uuid4())
        _temp_storage[task_id] = {
            'image_array': result['image_array'],
            'bounds': result['bounds'],
            'shape': result['shape'],
            'scale': result['scale']
        }

        return FetchImageryResponse(
            status="success",
            shape=list(result['shape']),
            bounds=result['bounds'],
            message=f"影像获取成功: {result['shape'][1]}x{result['shape'][2]} 像元, 64波段. task_id={task_id}"
        )

    except Exception as e:
        logger.error(f"Fetch imagery failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/fetch-embedding-preview")
async def api_fetch_embedding_preview(request: PredictRequest):
    """
    API端点: 仅获取Embedding影像并生成RGB预览 (不运行模型推理)
    用于在地图上展示Satellite Embedding可视化
    """
    try:
        geojson_dict = {
            "type": request.geojson.type,
            "coordinates": request.geojson.coordinates
        }

        result = fetch_embedding_preview(geojson_dict, request.year)

        return JSONResponse({
            'status': result['status'],
            'embedding_image': result.get('embedding_image'),
            'bounds': result.get('bounds'),
            'shape': result.get('shape'),
            'message': result.get('message', '')
        })

    except Exception as e:
        logger.error(f"Fetch embedding preview failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict", response_model=PredictResponse)
async def api_predict(request: PredictRequest):
    """
    API端点 2: 水稻预测
    接收ROI坐标，执行完整的GEE数据获取 + 模型推理 + 可视化流程
    """
    try:
        geojson_dict = {
            "type": request.geojson.type,
            "coordinates": request.geojson.coordinates
        }

        result = predict_rice(geojson_dict, request.year)

        return PredictResponse(
            status=result['status'],
            prediction_image=result.get('prediction_image'),
            embedding_image=result.get('embedding_image'),
            bounds=result.get('bounds'),
            shape=result.get('shape'),
            stats=result.get('stats'),
            message=result.get('message', '')
        )

    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict-from-file")
async def api_predict_from_file(file: UploadFile = File(...)):
    """
    备选端点: 从上传的GeoTIFF文件执行预测 (无需GEE)
    适用于离线环境或自定义影像
    """
    from model import load_model, run_inference

    try:
        # 保存上传文件到临时目录
        with tempfile.NamedTemporaryFile(delete=False, suffix='.tif') as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        # 加载并推理
        import rasterio
        import numpy as np

        with rasterio.open(tmp_path) as src:
            image = src.read().astype(np.float32)
            bounds = src.bounds

        model = get_model()
        prob_map = run_inference(model, image)

        from services.prediction_service import prob_map_to_image
        png_bytes = prob_map_to_image(prob_map)
        import base64
        b64_image = base64.b64encode(png_bytes).decode('utf-8')

        rice_pixels = int((prob_map >= 0.5).sum())
        total_pixels = prob_map.size

        os.unlink(tmp_path)

        return PredictResponse(
            status="success",
            prediction_image=b64_image,
            bounds={
                'west': bounds.left, 'south': bounds.bottom,
                'east': bounds.right, 'north': bounds.top
            },
            shape=list(image.shape),
            stats={
                'rice_pixels': rice_pixels,
                'total_pixels': int(total_pixels),
                'rice_ratio': round(rice_pixels / total_pixels, 4),
                'rice_area_km2': round(rice_pixels * 900 / 1e6, 2),
                'mean_probability': round(float(prob_map.mean()), 4)
            },
            message=f"预测完成: 水稻像元占比 {rice_pixels/total_pixels:.1%}"
        )

    except Exception as e:
        logger.error(f"File prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/cache/status")
async def cache_status():
    """查看缓存统计信息"""
    try:
        cache = PatchCache()
        stats = cache.get_stats()
        return {"status": "success", **stats}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/cache/clear")
async def cache_clear():
    """清空缓存"""
    try:
        cache = PatchCache()
        cache.clear()
        return {"status": "success", "message": "缓存已清空"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 静态文件服务 (前端) ====================
frontend_path = os.path.join(os.path.dirname(__file__), '..', 'frontend')
if os.path.exists(frontend_path):
    # 分别挂载 css 和 js 目录，使HTML中能用相对路径引用
    css_dir = os.path.join(frontend_path, 'css')
    js_dir = os.path.join(frontend_path, 'js')
    if os.path.exists(css_dir):
        app.mount("/css", StaticFiles(directory=css_dir), name="css")
    if os.path.exists(js_dir):
        app.mount("/js", StaticFiles(directory=js_dir), name="js")
    # 挂载整个frontend目录 (用于其他静态资源)
    app.mount("/frontend", StaticFiles(directory=frontend_path), name="frontend-assets")

    @app.get("/", response_class=HTMLResponse)
    async def serve_frontend():
        """提供前端首页"""
        with open(os.path.join(frontend_path, 'index.html'), 'r', encoding='utf-8') as f:
            return f.read()


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
