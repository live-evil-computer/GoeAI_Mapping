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
# 按 backend/.env 的绝对路径加载，避免从其他工作目录启动时找不到
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env'))

from pydantic import BaseModel, Field

from fastapi import FastAPI, HTTPException, UploadFile, File, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, RedirectResponse

# 将backend目录添加到path，确保模块导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from services.gee_service import fetch_embedding_imagery, initialize_gee
from services.prediction_service import (
    predict_rice, get_model, fetch_embedding_preview,
    download_imagery, predict_from_array, threshold_from_prob_map,
    select_model, get_current_model_info, scan_architectures,
)
from services.cache_service import PatchCache
from services.task_manager import TaskManager
from services.storage_service import StorageService
from services.auth_service import AuthService, COOKIE_NAME, SESSION_TTL, REMEMBER_TTL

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

# CORS配置 - 默认允许全部来源；可通过 CORS_ORIGINS 环境变量限制为具体域名(逗号分隔)
_cors_origins_raw = os.environ.get('CORS_ORIGINS', '').strip()
_cors_origins = [o.strip() for o in _cors_origins_raw.split(',') if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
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
    max_probability: Optional[float] = None
    min_probability: Optional[float] = None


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
    task_id: Optional[str] = None
    embedding_image: Optional[str] = None
    shape: Optional[List[int]] = None
    bounds: Optional[Dict[str, float]] = None
    message: str


class PredictFromTaskRequest(BaseModel):
    task_id: str = Field(..., description="download-imagery 返回的 task_id")
    threshold: Optional[float] = Field(None, description="概率阈值，默认0.5", ge=0.1, le=0.9)


class ThresholdFromTaskRequest(BaseModel):
    task_id: str = Field(..., description="predict 任务返回的 task_id (需已预测)")
    threshold: float = Field(..., description="新的概率阈值", ge=0.05, le=0.95)
    mode: Optional[str] = Field('binary', description="'binary' 二元分类图 / 'heatmap' 热力图")


class DownloadTaskRequest(BaseModel):
    geojson: GeoJSONGeometry = Field(..., description="ROI的GeoJSON几何对象")
    year: int = Field(2024, description="数据年份", ge=2018, le=2025)


class PredictTaskRequest(BaseModel):
    download_task_id: str = Field(..., description="下载任务的 task_id")
    threshold: Optional[float] = Field(None, description="概率阈值", ge=0.1, le=0.9)


# ==================== 临时存储 (旧端点兼容) ====================
# 限制最多保留 MAX_TEMP_ITEMS 条，防止内存泄漏
_temp_storage: Dict[str, Dict] = {}
_MAX_TEMP_ITEMS = 5

# ==================== 任务队列管理器 ====================
task_manager = TaskManager(max_workers=2, timeout_seconds=600)  # 全局默认600s，任务级超时在create_task中覆盖
storage_service = StorageService()
auth_service = AuthService()


# ==================== 登录认证 ====================
_PUBLIC_API_PATHS = {'/api/health', '/api/docs', '/api/redoc', '/api/openapi.json'}


def _current_user(request: Request) -> Optional[str]:
    """从 Cookie 解析当前登录用户 (未登录返回 None)"""
    return auth_service.verify_token(request.cookies.get(COOKIE_NAME))


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    """除公开路径外，所有 /api/* 接口都要求登录"""
    path = request.url.path
    if path.startswith('/api/') and not path.startswith('/api/auth/') \
            and path not in _PUBLIC_API_PATHS:
        username = _current_user(request)
        if not username:
            return JSONResponse(status_code=401, content={'detail': '未登录或登录已过期'})
        request.state.username = username
    return await call_next(request)


class LoginRequest(BaseModel):
    username: str = Field(..., description="用户名")
    password: str = Field(..., description="密码")
    remember: bool = Field(False, description="记住登录状态 7 天")


@app.post("/api/auth/login")
async def api_auth_login(payload: LoginRequest, response: Response):
    """登录: 校验账号密码并写入 HttpOnly Cookie 会话"""
    if not auth_service.verify_credentials(payload.username, payload.password):
        raise HTTPException(status_code=401, detail='用户名或密码错误')
    ttl = REMEMBER_TTL if payload.remember else SESSION_TTL
    token = auth_service.create_token(payload.username, ttl)
    response.set_cookie(
        COOKIE_NAME, token,
        httponly=True, samesite='lax', path='/',
        max_age=ttl if payload.remember else None,
    )
    logger.info(f"User login: {payload.username} (remember={payload.remember})")
    return {'status': 'success', 'username': payload.username}


@app.post("/api/auth/logout")
async def api_auth_logout(response: Response):
    """退出登录: 清除会话 Cookie"""
    response.delete_cookie(COOKIE_NAME, path='/')
    return {'status': 'success'}


@app.get("/api/auth/me")
async def api_auth_me(request: Request):
    """当前登录状态"""
    username = _current_user(request)
    return {'authenticated': username is not None, 'username': username}


# ==================== API 端点 ====================
# 说明: 涉及 GEE 下载/模型推理/栅格读写的耗时接口使用同步 def (不带 async)，
# FastAPI 会自动将其放入线程池执行，避免阻塞事件循环影响其他请求

@app.on_event("startup")
async def startup_event():
    """应用启动时：写 PID 文件，方便快速关闭；不加载模型/GEE（延迟到首次使用）"""
    logger.info("=== GeoAI Rice Mapping API Starting ===")

    # 写 PID 文件，供 stop.bat 快速定位进程
    pid = os.getpid()
    project_root = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
    pid_file = os.path.join(project_root, 'server.pid')
    try:
        with open(pid_file, 'w') as f:
            f.write(str(pid))
        logger.info(f"PID file written: {pid_file} ({pid})")
    except Exception as e:
        logger.warning(f"Failed to write PID file: {e}")


@app.get("/api/health")
async def health_check():
    """健康检查端点"""
    return {
        "status": "healthy",
        "service": "GeoAI Rice Mapping API",
        "version": "1.0.0"
    }


@app.post("/api/fetch-imagery", response_model=FetchImageryResponse)
def api_fetch_imagery(request: FetchImageryRequest):
    """
    API端点: 下载64波段 Satellite Embedding 影像 + 生成RGB预览
    下载完成后返回 task_id，前端可用该 task_id 调用 /api/predict-from-task 执行预测
    """
    try:
        geojson_dict = {
            "type": request.geojson.type,
            "coordinates": request.geojson.coordinates
        }

        result = download_imagery(geojson_dict, request.year)

        if result['status'] != 'success':
            raise HTTPException(status_code=500, detail=result.get('message', '下载失败'))

        # 存储到临时存储，超限时淘汰最旧的条目
        task_id = str(uuid.uuid4())
        if len(_temp_storage) >= _MAX_TEMP_ITEMS:
            oldest_key = next(iter(_temp_storage))
            _temp_storage.pop(oldest_key)
            logger.info(f"Temp storage full, evicted oldest: {oldest_key}")
        _temp_storage[task_id] = {
            'image_array': result['image_array'],
            'bounds': result['bounds'],
            'shape': result['shape'],
            'scale': result['scale']
        }

        return FetchImageryResponse(
            status="success",
            task_id=task_id,
            embedding_image=result['embedding_image'],
            shape=list(result['shape']),
            bounds=result['bounds'],
            message=result['message']
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Fetch imagery failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/fetch-embedding-preview")
def api_fetch_embedding_preview(request: PredictRequest):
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
def api_predict(request: PredictRequest):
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


@app.post("/api/predict-from-task", response_model=PredictResponse)
def api_predict_from_task(request: PredictFromTaskRequest):
    """
    API端点: 基于已下载的影像(task_id)执行预测
    需先调用 /api/fetch-imagery 获取 task_id
    返回热力图 (jet 色彩) 展示完整概率分布，prob_map 缓存到 task_id 供后续阈值调整
    """
    if request.task_id not in _temp_storage:
        raise HTTPException(status_code=404, detail=f"task_id {request.task_id} 不存在或已过期，请重新获取影像")

    stored = _temp_storage[request.task_id]
    try:
        logger.info(f"Predict from task {request.task_id}, shape={stored['shape']}")
        pred_result = predict_from_array(
            stored['image_array'], stored['bounds'], stored['scale'],
            threshold=request.threshold
        )

        # 缓存 prob_map 供后续阈值调整使用 (无需重新推理)
        _temp_storage[request.task_id]['prob_map'] = pred_result['prob_map']

        return PredictResponse(
            status="success",
            prediction_image=pred_result['prediction_image'],
            embedding_image=None,
            bounds=pred_result['bounds'],
            shape=list(stored['image_array'].shape),
            stats=pred_result['stats'],
            message=pred_result['message']
        )

    except Exception as e:
        logger.error(f"Predict from task failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/threshold-from-task", response_model=PredictResponse)
def api_threshold_from_task(request: ThresholdFromTaskRequest, http_req: Request):
    """
    API端点: 基于已缓存的 prob_map + 新阈值，重新生成可视化 + 统计 (无需重新推理)
    优先从 TaskManager 获取 prob_map (predict task_id)，兼容旧 _temp_storage
    """
    # 优先从 TaskManager 获取 (仅限当前用户的预测任务)
    task = task_manager.get_task(request.task_id, owner=http_req.state.username)
    if task and task.status == 'completed' and task.prob_map is not None:
        try:
            result = threshold_from_prob_map(
                task.prob_map, task.bounds, task.scale,
                threshold=request.threshold, mode=request.mode
            )
            return PredictResponse(
                status="success",
                prediction_image=result['prediction_image'],
                embedding_image=None,
                bounds=result['bounds'],
                shape=list(task.prob_map.shape),
                stats=result['stats'],
                message=result['message']
            )
        except Exception as e:
            logger.error(f"Threshold from task failed: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    # 兼容旧 _temp_storage
    if request.task_id in _temp_storage:
        stored = _temp_storage[request.task_id]
        if 'prob_map' not in stored:
            raise HTTPException(status_code=400, detail=f"task_id {request.task_id} 尚未执行预测")
        try:
            result = threshold_from_prob_map(
                stored['prob_map'], stored['bounds'], stored['scale'],
                threshold=request.threshold, mode=request.mode
            )
            return PredictResponse(
                status="success",
                prediction_image=result['prediction_image'],
                embedding_image=None,
                bounds=result['bounds'],
                shape=list(stored['prob_map'].shape),
                stats=result['stats'],
                message=result['message']
            )
        except Exception as e:
            logger.error(f"Threshold from task failed: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    raise HTTPException(status_code=404, detail=f"task_id {request.task_id} 不存在或未完成预测")


# ==================== 任务队列 API (GEE 风格) ====================

@app.post("/api/tasks/download")
async def api_create_download_task(request: DownloadTaskRequest, http_req: Request):
    """创建异步下载任务，立即返回 task_id，后台执行 64 波段下载"""
    geojson_dict = {
        "type": request.geojson.type,
        "coordinates": request.geojson.coordinates
    }
    task_id = task_manager.create_task(
        task_type='download',
        description=f'下载影像 {request.year}',
        roi_geojson=geojson_dict,
        year=request.year,
        owner=http_req.state.username,
    )
    task_manager.submit_download(task_id, geojson_dict, request.year)
    return {"task_id": task_id, "status": "pending"}


@app.post("/api/tasks/preview")
async def api_create_preview_task(request: DownloadTaskRequest, http_req: Request):
    """创建异步预览任务，3 波段 RGB 快速预览"""
    geojson_dict = {
        "type": request.geojson.type,
        "coordinates": request.geojson.coordinates
    }
    task_id = task_manager.create_task(
        task_type='preview',
        description=f'预览影像 {request.year}',
        roi_geojson=geojson_dict,
        year=request.year,
        owner=http_req.state.username,
    )
    task_manager.submit_preview(task_id, geojson_dict, request.year)
    return {"task_id": task_id, "status": "pending"}


@app.post("/api/tasks/predict")
async def api_create_predict_task(request: PredictTaskRequest, http_req: Request):
    """创建异步预测任务，基于已完成的下载任务执行推理"""
    download_task = task_manager.get_task(request.download_task_id, owner=http_req.state.username)
    if not download_task:
        raise HTTPException(status_code=404, detail=f"下载任务 {request.download_task_id} 不存在")
    if download_task.status != 'completed':
        raise HTTPException(
            status_code=400,
            detail=f"下载任务未完成 (当前状态: {download_task.status})"
        )

    task_id = task_manager.create_task(
        task_type='predict',
        description='水稻预测',
        owner=http_req.state.username,
    )
    task_manager.submit_predict(task_id, request.download_task_id, request.threshold)
    return {"task_id": task_id, "status": "pending"}


@app.get("/api/tasks")
async def api_list_tasks(http_req: Request):
    """列出当前用户的任务及其状态"""
    tasks = task_manager.get_all_tasks(owner=http_req.state.username)
    return {
        "tasks": [
            {
                "task_id": t.task_id,
                "task_type": t.task_type,
                "description": t.description,
                "status": t.status,
                "progress": round(t.progress, 3),
                "progress_message": t.progress_message,
                "error": t.error,
                "created_at": t.created_at,
                "completed_at": t.completed_at,
                "year": t.year,
                "result": t.result if t.status == 'completed' else None,
            }
            for t in tasks
        ]
    }


@app.get("/api/tasks/{task_id}")
async def api_get_task(task_id: str, http_req: Request):
    """查询单个任务状态"""
    task = task_manager.get_task(task_id, owner=http_req.state.username)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {
        "task_id": task.task_id,
        "task_type": task.task_type,
        "description": task.description,
        "status": task.status,
        "progress": round(task.progress, 3),
        "progress_message": task.progress_message,
        "error": task.error,
        "created_at": task.created_at,
        "started_at": task.started_at,
        "completed_at": task.completed_at,
        "result": task.result if task.status == 'completed' else None,
    }


@app.delete("/api/tasks/{task_id}")
async def api_delete_task(task_id: str, http_req: Request):
    """删除已完成/失败的任务"""
    task = task_manager.get_task(task_id, owner=http_req.state.username)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    if task.status in ('pending', 'running'):
        raise HTTPException(status_code=400, detail="无法删除正在运行的任务")
    task_manager.delete_task(task_id, owner=http_req.state.username)
    return {"status": "success", "message": "任务已删除"}


@app.post("/api/tasks/{task_id}/cancel")
async def api_cancel_task(task_id: str, http_req: Request):
    """取消正在运行或等待中的任务"""
    success = task_manager.cancel_task(task_id, owner=http_req.state.username)
    if not success:
        task = task_manager.get_task(task_id, owner=http_req.state.username)
        if not task:
            raise HTTPException(status_code=404, detail="任务不存在")
        raise HTTPException(status_code=400, detail="只能取消等待中或运行中的任务")
    return {"status": "success", "message": "任务已取消"}


@app.post("/api/predict-from-file")
async def api_predict_from_file(file: UploadFile = File(...)):
    """
    备选端点: 从上传的GeoTIFF文件执行预测 (无需GEE)
    适用于离线环境或自定义影像
    """
    # 文件大小校验 (最大 50MB)
    MAX_FILE_SIZE = 50 * 1024 * 1024
    content_type = file.content_type or ''
    filename = file.filename or ''

    # 检查文件扩展名
    if not filename.lower().endswith('.tif') and not filename.lower().endswith('.tiff'):
        raise HTTPException(status_code=400, detail=f"不支持的文件类型: {filename}，请上传 GeoTIFF (.tif/.tiff) 文件")

    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"文件过大 ({len(content)/1024/1024:.1f}MB)，最大允许 50MB"
        )

    from model import load_model, run_inference

    try:
        # 保存上传文件到临时目录
        with tempfile.NamedTemporaryFile(delete=False, suffix='.tif') as tmp:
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


# ==================== 预测结果存储 API ====================

class SavePredictionRequest(BaseModel):
    predict_task_id: str
    year: int
    threshold: float


@app.post("/api/storage/save")
def api_save_prediction(request: SavePredictionRequest, http_req: Request):
    """存储当前预测结果 (prob_map + threshold → 分类 GeoTIFF)"""
    task = task_manager.get_task(request.predict_task_id, owner=http_req.state.username)
    if not task:
        raise HTTPException(status_code=404, detail=f"任务 {request.predict_task_id} 不存在")
    if task.status != 'completed':
        raise HTTPException(status_code=400, detail=f"任务未完成 (当前: {task.status})")
    if task.prob_map is None:
        raise HTTPException(status_code=400, detail="任务无 prob_map 数据")

    try:
        result = storage_service.save_prediction(
            prob_map=task.prob_map,
            valid_mask=task.valid_mask,
            bounds=task.bounds,
            scale=task.scale,
            year=request.year,
            threshold=request.threshold,
            owner=http_req.state.username,
        )
        return {"status": "success", "prediction": result}
    except Exception as e:
        logger.error(f"Save prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/storage")
async def api_list_predictions(http_req: Request):
    """列出当前用户已存储的预测结果"""
    try:
        predictions = storage_service.list_predictions(owner=http_req.state.username)
        return {"status": "success", "predictions": predictions}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/storage/{pred_id}")
def api_get_prediction(pred_id: str, http_req: Request):
    """获取已存储预测结果的叠加图"""
    result = storage_service.get_prediction_overlay(
        pred_id, owner=http_req.state.username)
    if not result:
        raise HTTPException(status_code=404, detail="预测结果不存在")
    return {"status": "success", **result}


@app.delete("/api/storage/{pred_id}")
async def api_delete_prediction(pred_id: str, http_req: Request):
    """删除已存储的预测结果"""
    deleted = storage_service.delete_prediction(
        pred_id, owner=http_req.state.username)
    if not deleted:
        raise HTTPException(status_code=404, detail="预测结果不存在")
    return {"status": "success", "message": "已删除"}


@app.get("/api/storage/{pred_id}/download")
async def api_download_prediction(pred_id: str, http_req: Request):
    """下载单条预测结果的 GeoTIFF 文件"""
    file_path = storage_service.get_prediction_file(
        pred_id, owner=http_req.state.username)
    if not file_path:
        raise HTTPException(status_code=404, detail="预测结果不存在")
    return FileResponse(
        file_path,
        media_type='image/tiff',
        filename=os.path.basename(file_path),
    )


# ==================== 模型选择 API ====================

class ModelSelectRequest(BaseModel):
    arch: str = Field(..., description="架构名称 (如 'unet')")
    weight: str = Field(..., description="权重文件名 (如 'unet64_V3_round7.pth')")


@app.get("/api/models")
def api_list_models():
    """列出所有可用架构、权重及当前模型信息"""
    architectures = scan_architectures()
    current = get_current_model_info()
    return {
        "status": "success",
        "architectures": architectures,
        "current": current,
    }


@app.post("/api/models/select")
def api_select_model(request: ModelSelectRequest):
    """切换当前模型架构和权重"""
    try:
        result = select_model(request.arch, request.weight)
        return {"status": "success", "current": result}
    except Exception as e:
        logger.error(f"Model select failed: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail=str(e))


class RenameRequest(BaseModel):
    name: str


@app.put("/api/storage/{pred_id}/rename")
async def api_rename_prediction(pred_id: str, request: RenameRequest, http_req: Request):
    """重命名预测记录"""
    renamed = storage_service.rename_prediction(
        pred_id, request.name, owner=http_req.state.username)
    if not renamed:
        raise HTTPException(status_code=404, detail="预测结果不存在")
    return {"status": "success", "message": "已重命名"}


# ==================== 训练数据 API (v2.3) ====================

class TrainingLabelPreviewRequest(BaseModel):
    geojson: GeoJSONGeometry = Field(..., description="训练ROI的GeoJSON几何对象")
    year: int = Field(2024, description="数据年份", ge=2018, le=2025)
    date_start: str = Field(..., description="移栽期起始 'YYYY-MM-DD'")
    date_end: str = Field(..., description="移栽期结束 'YYYY-MM-DD'")
    sources: List[str] = Field(..., description="卫星源列表 ['SENTINEL_2','LANDSAT_8','LANDSAT_9','HLSS30']")


class TrainingPrepareRequest(BaseModel):
    geojson: GeoJSONGeometry = Field(..., description="训练ROI的GeoJSON几何对象")
    year: int = Field(2024, description="数据年份", ge=2018, le=2025)
    date_start: str = Field(..., description="移栽期起始 'YYYY-MM-DD'")
    date_end: str = Field(..., description="移栽期结束 'YYYY-MM-DD'")
    sources: List[str] = Field(..., description="卫星源列表 ['SENTINEL_2','LANDSAT_8','LANDSAT_9','HLSS30']")
    training_image: Optional[str] = Field('EMBEDDING_V1', description="训练影像源 (默认EMBEDDING_V1)")
    dataset_name: Optional[str] = Field(None, description="训练集命名 (不填则自动生成)")


@app.post("/api/training/preview-labels")
async def api_training_preview_labels(request: TrainingLabelPreviewRequest, http_req: Request):
    """
    创建异步伪标签预览任务
    返回 task_id，前端轮询 /api/tasks/{task_id} 获取结果
    """
    geojson_dict = {
        "type": request.geojson.type,
        "coordinates": request.geojson.coordinates
    }

    task_id = task_manager.create_task(
        task_type='training_label_preview',
        description=f'伪标签预览 {request.year}',
        roi_geojson=geojson_dict,
        year=request.year,
        timeout_seconds=600,  # 伪标签预览最多10分钟
        owner=http_req.state.username,
    )
    task_manager.submit_label_preview(
        task_id, geojson_dict, request.year,
        request.date_start, request.date_end, request.sources
    )
    return {"task_id": task_id, "status": "pending"}


@app.post("/api/training/prepare-data")
async def api_training_prepare_data(request: TrainingPrepareRequest, http_req: Request):
    """
    创建异步训练数据准备任务
    流程: 光学影像合成 → TriMask-RVW → Embedding下载 → 256×256切分 → 存储
    """
    geojson_dict = {
        "type": request.geojson.type,
        "coordinates": request.geojson.coordinates
    }

    task_id = task_manager.create_task(
        task_type='training_data_gen',
        description=f'训练数据准备 {request.year}',
        roi_geojson=geojson_dict,
        year=request.year,
        timeout_seconds=3600,  # 训练数据准备最长1小时（含大量patch下载）
        owner=http_req.state.username,
    )
    task_manager.submit_training_data_gen(
        task_id, geojson_dict, request.year,
        request.date_start, request.date_end,
        request.sources, request.dataset_name,
        training_image_source=request.training_image or 'EMBEDDING_V1',
    )
    return {"task_id": task_id, "status": "pending"}


@app.get("/api/training/datasets")
async def api_training_list_datasets():
    """列出所有已准备的训练数据集"""
    try:
        from training.data_prep import list_datasets
        datasets = list_datasets()
        return {"status": "success", "datasets": datasets}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/training/datasets/{dataset_name}")
async def api_training_delete_dataset(dataset_name: str):
    """删除训练数据集"""
    try:
        from training.data_prep import delete_dataset
        deleted = delete_dataset(dataset_name)
        if not deleted:
            raise HTTPException(status_code=404, detail="数据集不存在")
        return {"status": "success", "message": f"已删除 {dataset_name}"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 训练模型 API (APD-DL v2.2 · SE-V1) ====================

class TrainingStartRequest(BaseModel):
    dataset_name: str = Field(..., description="训练数据集名称 (SE-V1 64波段)")
    arch: str = Field('unet', description="模型架构: unet | deeplabv3")
    mode: str = Field('scratch', description="训练模式: scratch | finetune")
    base_weight: Optional[str] = Field(None, description="fine-tune 的基础权重文件路径")
    rounds: int = Field(11, description="APD-DL 总轮数 (如 11=10轮PGPLR迭代+1轮重训; 1=单轮不更新)", ge=1, le=20)
    epochs: int = Field(9, description="迭代轮每轮 Epoch 数", ge=1, le=100)
    final_epochs: int = Field(32, description="末轮重训 Epoch 数 (rounds>1 时生效)", ge=1, le=200)
    batch_size: int = Field(15, description="Batch Size", ge=1, le=64)
    lr: float = Field(1e-4, description="学习率", ge=1e-6, le=1e-2)
    lr_schedule: str = Field('cosine', description="学习率调度: cosine | none")
    loss_mode: str = Field('paper', description="损失权重模式: paper (sqrt比例) | unweighted | legacy")
    refiner_mode: str = Field('paper', description="PGPLR 模式: paper | legacy | adaptive | threshold")
    pool_mode: str = Field('candidate_topk', description="PGPLR 分位池策略: candidate_topk | global_lock")
    tau_high: float = Field(0.90, description="升级概率阈值 tau_high", ge=0.5, le=0.99)
    tau_low: float = Field(0.10, description="降级概率阈值 tau_low", ge=0.01, le=0.5)
    top_k_pos: float = Field(0.015, description="候选池每轮最高升级比例 Top-k+", gt=0.0, le=0.5)
    top_k_neg: float = Field(0.020, description="候选池每轮最高降级比例 Top-k-", gt=0.0, le=0.5)
    quantile_pool: str = Field('train', description="分位统计池隔离范围: train | train_val | all")
    untilt: bool = Field(True, description="是否启用 WBCE logit q 空间反解校准")
    stability_enabled: bool = Field(False, description="是否启用末 K 个 Epoch 时序稳定性门控")
    prob_space: str = Field('q', description="评估概率空间: q (校准后) | p (原始)")
    final_threshold: str = Field('0.5', description="最终二值化阈值策略: '0.5' | 'li'")


@app.get("/api/training/models")
async def api_training_list_models():
    """列出可用于微调的预训练模型权重"""
    try:
        from model.registry import scan_architectures, resolve_weight_path
        results = []
        for arch_info in scan_architectures():
            for w in arch_info.get('weights', []):
                weight_path = resolve_weight_path(arch_info['name'], w['filename'])
                if weight_path is None:
                    continue
                results.append({
                    'name': w['filename'],
                    'path': weight_path,
                    'size_mb': round(w['size_mb'], 1) if w['size_mb'] else 0,
                    'arch': arch_info['name'],
                })
        return {"status": "success", "models": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/training/start")
async def api_training_start(request: TrainingStartRequest, http_req: Request):
    """启动异步训练任务"""
    # 验证数据集存在
    from training.data_prep import list_datasets
    datasets = list_datasets()
    if request.dataset_name not in [d['name'] for d in datasets]:
        raise HTTPException(status_code=404, detail=f"数据集 {request.dataset_name} 不存在")

    # 验证 fine-tune 权重
    if request.mode == 'finetune' and request.base_weight:
        if not os.path.exists(request.base_weight):
            raise HTTPException(status_code=400, detail=f"基础权重文件不存在: {request.base_weight}")

    task_id = task_manager.create_task(
        task_type='training',
        description=f"APD-DL v2.2 训练 {request.dataset_name} (SE-V1, R{request.rounds}, {request.pool_mode})",
        timeout_seconds=7200,  # 模型训练最长2小时
        owner=http_req.state.username,
    )

    train_config = {
        'dataset_name': request.dataset_name,
        'arch': request.arch,
        'mode': request.mode,
        'base_weight': request.base_weight,
        'rounds': request.rounds,
        'epochs': request.epochs,
        'final_epochs': request.final_epochs,
        'batch_size': request.batch_size,
        'lr': request.lr,
        'lr_schedule': request.lr_schedule,
        'loss_mode': request.loss_mode,
        'refiner_mode': request.refiner_mode,
        'pool_mode': request.pool_mode,
        'tau_high': request.tau_high,
        'tau_low': request.tau_low,
        'top_k_pos': request.top_k_pos,
        'top_k_neg': request.top_k_neg,
        'quantile_pool': request.quantile_pool,
        'untilt': request.untilt,
        'stability_enabled': request.stability_enabled,
        'prob_space': request.prob_space,
        'final_threshold': request.final_threshold,
    }
    task_manager.submit_training(task_id, train_config)

    return {"task_id": task_id, "status": "pending"}


@app.post("/api/training/cancel/{task_id}")
async def api_training_cancel(task_id: str, http_req: Request):
    """取消训练任务"""
    success = task_manager.cancel_task(task_id, owner=http_req.state.username)
    if not success:
        raise HTTPException(status_code=400, detail="任务不存在或无法取消")
    return {"status": "success", "message": "任务已取消"}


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

    def _read_frontend_file(filename: str) -> str:
        with open(os.path.join(frontend_path, filename), 'r', encoding='utf-8') as f:
            return f.read()

    @app.get("/login", response_class=HTMLResponse)
    async def serve_login():
        """登录页"""
        return _read_frontend_file('login.html')

    @app.get("/", response_class=HTMLResponse)
    async def serve_frontend(request: Request):
        """提供前端首页 (需登录)"""
        if not _current_user(request):
            return RedirectResponse('/login')
        return _read_frontend_file('index.html')

    @app.get("/training", response_class=HTMLResponse)
    async def serve_training(request: Request):
        """提供训练模式页面 (需登录)"""
        if not _current_user(request):
            return RedirectResponse('/login')
        return _read_frontend_file('training.html')


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        log_level="info"
    )
