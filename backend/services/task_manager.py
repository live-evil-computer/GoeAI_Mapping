"""
任务队列管理模块
GEE 风格的后台任务执行：非阻塞下载/预测 + 进度反馈 + 超时/失败处理

核心组件:
- TaskInfo: 单个任务的状态数据
- TaskManager: 管理任务生命周期 (创建/提交/查询/删除)，使用 ThreadPoolExecutor 后台执行
"""
import os
import time
import uuid
import logging
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from concurrent.futures import ThreadPoolExecutor, Future

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TaskInfo:
    """单个任务的状态信息"""
    task_id: str
    task_type: str                        # 'download' | 'predict' | 'preview' | 'training_data_gen' | 'training_label_preview' | 'training'
    description: str
    status: str = 'pending'               # 'pending' | 'running' | 'completed' | 'failed' | 'timeout'
    progress: float = 0.0                 # 0.0 - 1.0
    progress_message: str = ''
    result: Optional[Dict[str, Any]] = None  # 完成时的返回数据
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    roi_geojson: Optional[Dict] = None
    year: Optional[int] = None
    owner: Optional[str] = None                # 任务归属用户 (用于数据隔离)
    timeout_seconds: Optional[float] = None  # 任务级超时 (None=使用全局默认值)
    cancelled: bool = False                   # 取消标记，线程 worker 检查此标记提前退出

    # 数据缓存字段 (替代旧的 _temp_storage)
    image_array: Optional[np.ndarray] = None  # download 完成时存储
    bounds: Optional[Dict] = None
    shape: Optional[List[int]] = None
    scale: Optional[float] = None
    prob_map: Optional[np.ndarray] = None     # predict 完成时存储
    valid_mask: Optional[np.ndarray] = None   # predict 完成时存储 (有效像素掩膜)


class TaskManager:
    """
    任务队列管理器 (单例)
    使用 ThreadPoolExecutor 后台执行阻塞任务 (GEE下载/模型推理)
    """

    def __init__(self, max_workers: int = 2, timeout_seconds: int = 600):
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix='task')
        self._tasks: Dict[str, TaskInfo] = {}
        self._futures: Dict[str, Future] = {}
        self._lock = threading.Lock()
        self._timeout_seconds = timeout_seconds
        self._completed_task_ttl = 3600  # 已完成任务保留1小时后自动清理（秒）

        logger.info(f"TaskManager initialized (max_workers={max_workers}, default_timeout={timeout_seconds}s)")

    def create_task(self, task_type: str, description: str,
                    roi_geojson: Optional[Dict] = None,
                    year: Optional[int] = None,
                    timeout_seconds: Optional[float] = None,
                    owner: Optional[str] = None) -> str:
        """创建新任务，返回 task_id"""
        task_id = uuid.uuid4().hex[:12]
        task = TaskInfo(
            task_id=task_id,
            task_type=task_type,
            description=description,
            roi_geojson=roi_geojson,
            year=year,
            timeout_seconds=timeout_seconds,
            owner=owner,
        )
        with self._lock:
            self._tasks[task_id] = task
        logger.info(f"Task created: {task_id} ({task_type}, {description})"
                    f"{f' timeout={timeout_seconds}s' if timeout_seconds else ''}")
        return task_id

    def submit_download(self, task_id: str, geojson: Dict, year: int):
        """提交下载任务到线程池"""
        task = self._tasks.get(task_id)
        if not task:
            logger.error(f"submit_download: task {task_id} not found")
            return

        def _do_download():
            try:
                from services.gee_service import initialize_gee
                from services.prediction_service import download_imagery

                with self._lock:
                    if task.cancelled:
                        return
                    task.status = 'running'
                    task.started_at = time.time()

                # 确保GEE已初始化 (幂等)
                initialize_gee()

                def progress_cb(current, total, message=''):
                    self.update_progress(task_id, current, total, message)

                result = download_imagery(geojson, year, progress_callback=progress_cb)

                if result.get('status') == 'success':
                    with self._lock:
                        if task.cancelled:
                            return
                        task.image_array = result['image_array']
                        task.bounds = result['bounds']
                        task.shape = result['shape']
                        task.scale = result['scale']
                        task.result = {
                            'embedding_image': result.get('embedding_image'),
                            'bounds': result['bounds'],
                            'shape': list(result['shape']),
                            'message': result.get('message', '下载完成'),
                        }
                        task.status = 'completed'
                        task.progress = 1.0
                        task.progress_message = '完成'
                        task.completed_at = time.time()
                    logger.info(f"Download task {task_id} completed: {task.shape}")
                else:
                    raise RuntimeError(result.get('message', '下载失败'))

            except Exception as e:
                logger.error(f"Download task {task_id} failed: {e}", exc_info=True)
                with self._lock:
                    if task.cancelled:
                        return
                    task.status = 'failed'
                    task.error = str(e)
                    task.completed_at = time.time()

        future = self._executor.submit(_do_download)
        with self._lock:
            self._futures[task_id] = future
            self._cleanup_completed()

    def submit_preview(self, task_id: str, geojson: Dict, year: int):
        """提交预览任务到线程池 (3波段 RGB, 快速)"""
        task = self._tasks.get(task_id)
        if not task:
            logger.error(f"submit_preview: task {task_id} not found")
            return

        def _do_preview():
            try:
                from services.gee_service import initialize_gee
                from services.prediction_service import fetch_embedding_preview

                with self._lock:
                    if task.cancelled:
                        return
                    task.status = 'running'
                    task.started_at = time.time()
                    task.progress_message = '获取 RGB 预览...'

                initialize_gee()

                result = fetch_embedding_preview(geojson, year)

                if result.get('status') == 'success':
                    with self._lock:
                        if task.cancelled:
                            return
                        task.bounds = result.get('bounds')
                        task.result = {
                            'embedding_image': result.get('embedding_image'),
                            'bounds': result.get('bounds'),
                            'shape': result.get('shape'),
                            'message': result.get('message', '预览完成'),
                        }
                        task.status = 'completed'
                        task.progress = 1.0
                        task.progress_message = '完成'
                        task.completed_at = time.time()
                    logger.info(f"Preview task {task_id} completed")
                else:
                    raise RuntimeError(result.get('message', '预览失败'))

            except Exception as e:
                logger.error(f"Preview task {task_id} failed: {e}", exc_info=True)
                with self._lock:
                    if task.cancelled:
                        return
                    task.status = 'failed'
                    task.error = str(e)
                    task.completed_at = time.time()

        future = self._executor.submit(_do_preview)
        with self._lock:
            self._futures[task_id] = future
            self._cleanup_completed()

    def submit_predict(self, task_id: str, download_task_id: str,
                       threshold: Optional[float] = None):
        """提交预测任务到线程池"""
        task = self._tasks.get(task_id)
        if not task:
            logger.error(f"submit_predict: task {task_id} not found")
            return

        download_task = self._tasks.get(download_task_id)
        if not download_task or download_task.status != 'completed':
            with self._lock:
                task.status = 'failed'
                task.error = f"下载任务 {download_task_id} 不存在或未完成"
                task.completed_at = time.time()
            return

        if download_task.image_array is None:
            with self._lock:
                task.status = 'failed'
                task.error = "下载任务的影像数据为空"
                task.completed_at = time.time()
            return

        image_array = download_task.image_array
        bounds = download_task.bounds
        scale = download_task.scale

        def _do_predict():
            try:
                from services.prediction_service import predict_from_array

                with self._lock:
                    if task.cancelled:
                        return
                    task.status = 'running'
                    task.started_at = time.time()
                    task.progress_message = '推理中...'

                result = predict_from_array(image_array, bounds, scale, threshold)

                # 计算有效像素掩膜 (embedding 非全零的区域)
                valid_mask = np.any(image_array != 0, axis=0)

                with self._lock:
                    if task.cancelled:
                        return
                    task.prob_map = result.get('prob_map')
                    task.valid_mask = valid_mask
                    task.bounds = bounds
                    task.scale = scale
                    task.result = {
                        'prediction_image': result.get('prediction_image'),
                        'bounds': bounds,
                        'stats': result.get('stats'),
                        'message': result.get('message', '预测完成'),
                    }
                    task.status = 'completed'
                    task.progress = 1.0
                    task.progress_message = '完成'
                    task.completed_at = time.time()
                logger.info(f"Predict task {task_id} completed")

            except Exception as e:
                logger.error(f"Predict task {task_id} failed: {e}", exc_info=True)
                with self._lock:
                    if task.cancelled:
                        return
                    task.status = 'failed'
                    task.error = str(e)
                    task.completed_at = time.time()

        future = self._executor.submit(_do_predict)
        with self._lock:
            self._futures[task_id] = future
            self._cleanup_completed()

    def submit_training_data_gen(self, task_id: str, geojson: Dict, year: int,
                                  date_start: str, date_end: str,
                                  sources: list, dataset_name: str = None,
                                  training_image_source: str = 'EMBEDDING_V1'):
        """提交训练数据准备任务到线程池"""
        task = self._tasks.get(task_id)
        if not task:
            logger.error(f"submit_training_data_gen: task {task_id} not found")
            return

        def _do_data_gen():
            try:
                from services.gee_service import initialize_gee
                from training.data_prep import prepare_training_data

                with self._lock:
                    if task.cancelled:
                        return
                    task.status = 'running'
                    task.started_at = time.time()

                initialize_gee()

                def progress_cb(current, total, message=''):
                    self.update_progress(task_id, current, total, message)

                result = prepare_training_data(
                    geojson, year, date_start, date_end, sources,
                    dataset_name=dataset_name,
                    training_image_source=training_image_source,
                    progress_callback=progress_cb,
                )

                with self._lock:
                    if task.cancelled:
                        return
                    task.result = result
                    task.status = 'completed'
                    task.progress = 1.0
                    task.progress_message = f'完成: {result["num_patches"]} patches'
                    task.completed_at = time.time()
                logger.info(f"Training data gen {task_id} completed: {result}")

            except Exception as e:
                logger.error(f"Training data gen {task_id} failed: {e}", exc_info=True)
                with self._lock:
                    if task.cancelled:
                        return
                    task.status = 'failed'
                    task.error = str(e)
                    task.completed_at = time.time()

        future = self._executor.submit(_do_data_gen)
        with self._lock:
            self._futures[task_id] = future
            self._cleanup_completed()

    def submit_training(self, task_id: str, train_config: Dict):
        """提交 APD-DL v2.2 (SE-V1) 模型自训练任务到线程池"""
        task = self._tasks.get(task_id)
        if not task:
            logger.error(f"submit_training: task {task_id} not found")
            return

        def _do_training():
            try:
                from training.trainer import run_apd_dl_pipeline, TrainingCancelledError

                dataset_name = train_config['dataset_name']
                training_base_dir = train_config.get(
                    'training_base_dir',
                    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 'training_data')
                )
                weights_dir = train_config.get(
                    'weights_dir',
                    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 'weights')
                )

                with self._lock:
                    if task.cancelled:
                        return
                    task.status = 'running'
                    task.started_at = time.time()

                def progress_cb(current, total, message=''):
                    self.update_progress(task_id, current, total, message)

                def cancel_check() -> bool:
                    return bool(task.cancelled)

                progress_cb(1, 100, f'初始化 APD-DL v2.2 (SE-V1) 引擎: {dataset_name}...')

                result = run_apd_dl_pipeline(
                    dataset_name=dataset_name,
                    training_base_dir=training_base_dir,
                    weights_dir=weights_dir,
                    arch=train_config.get('arch', 'unet'),
                    mode=train_config.get('mode', 'scratch'),
                    base_weight=train_config.get('base_weight'),
                    rounds=train_config.get('rounds', 11),
                    epochs_per_round=train_config.get('epochs', 9),
                    final_epochs=train_config.get('final_epochs', 32),
                    batch_size=train_config.get('batch_size', 15),
                    lr=train_config.get('lr', 1e-4),
                    lr_schedule=train_config.get('lr_schedule', 'cosine'),
                    loss_mode=train_config.get('loss_mode', 'paper'),
                    refiner_mode=train_config.get('refiner_mode', 'paper'),
                    pool_mode=train_config.get('pool_mode', 'candidate_topk'),
                    tau_high=train_config.get('tau_high', 0.90),
                    tau_low=train_config.get('tau_low', 0.10),
                    top_k_pos=train_config.get('top_k_pos', 0.015),
                    top_k_neg=train_config.get('top_k_neg', 0.020),
                    quantile_pool=train_config.get('quantile_pool', 'train'),
                    untilt=train_config.get('untilt', True),
                    stability_enabled=train_config.get('stability_enabled', False),
                    prob_space=train_config.get('prob_space', 'q'),
                    final_threshold=train_config.get('final_threshold', '0.5'),
                    model_builder=train_config.get('model_builder'),
                    progress_callback=progress_cb,
                    cancel_check=cancel_check,
                )

                with self._lock:
                    if task.cancelled:
                        return
                    task.result = result
                    task.status = 'completed'
                    task.progress = 1.0
                    task.progress_message = (
                        f'训练完成 ({result["prob_space"]}@{result["final_threshold"]:.4f}): '
                        f'F1={result["final_metrics"]["f1"]:.4f}'
                    )
                    task.completed_at = time.time()
                logger.info(f"APD-DL v2.2 training task {task_id} completed: {result['final_metrics']}")

            except TrainingCancelledError:
                logger.info(f"Training task {task_id} cancelled gracefully")
                with self._lock:
                    task.status = 'cancelled'
                    task.progress_message = '已取消'
                    task.completed_at = time.time()
            except Exception as e:
                logger.error(f"Training task {task_id} failed: {e}", exc_info=True)
                with self._lock:
                    if task.cancelled:
                        return
                    task.status = 'failed'
                    task.error = str(e)
                    task.completed_at = time.time()

        future = self._executor.submit(_do_training)
        with self._lock:
            self._futures[task_id] = future
            self._cleanup_completed()

    def submit_label_preview(self, task_id: str, geojson: Dict, year: int,
                              date_start: str, date_end: str, sources: list):
        """提交伪标签预览任务到线程池"""
        task = self._tasks.get(task_id)
        if not task:
            logger.error(f"submit_label_preview: task {task_id} not found")
            return

        def _do_preview():
            try:
                from services.gee_service import initialize_gee
                from training.data_prep import generate_label_preview

                with self._lock:
                    if task.cancelled:
                        return
                    task.status = 'running'
                    task.started_at = time.time()

                initialize_gee()

                self.update_progress(task_id, 1, 3, '计算伪标签...')
                result = generate_label_preview(
                    geojson, year, date_start, date_end, sources
                )

                with self._lock:
                    if task.cancelled:
                        return
                    task.result = result
                    task.status = 'completed'
                    task.progress = 1.0
                    task.progress_message = '预览完成'
                    task.completed_at = time.time()
                logger.info(f"Label preview {task_id} completed")

            except Exception as e:
                logger.error(f"Label preview {task_id} failed: {e}", exc_info=True)
                with self._lock:
                    if task.cancelled:
                        return
                    task.status = 'failed'
                    task.error = str(e)
                    task.completed_at = time.time()

        future = self._executor.submit(_do_preview)
        with self._lock:
            self._futures[task_id] = future
            self._cleanup_completed()

    def update_progress(self, task_id: str, current: int, total: int, message: str = ''):
        """更新任务进度 (线程安全)"""
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return
            task.progress = current / total if total > 0 else 1.0
            task.progress_message = message

    def get_task(self, task_id: str, owner: Optional[str] = None) -> Optional[TaskInfo]:
        """获取单个任务 (含超时检测)；传入 owner 时只返回该用户自己的任务"""
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return None
            if owner is not None and task.owner != owner:
                return None
            self._check_timeout(task)
            return task

    def get_all_tasks(self, owner: Optional[str] = None) -> List[TaskInfo]:
        """获取任务列表 (按创建时间降序)；传入 owner 时只返回该用户自己的任务"""
        with self._lock:
            for t in self._tasks.values():
                self._check_timeout(t)
            tasks = self._tasks.values()
            if owner is not None:
                tasks = [t for t in tasks if t.owner == owner]
            return sorted(tasks, key=lambda t: t.created_at, reverse=True)

    def delete_task(self, task_id: str, owner: Optional[str] = None) -> bool:
        """删除任务 (仅允许删除已完成/失败/超时的任务)"""
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return False
            if owner is not None and task.owner != owner:
                return False
            if task.status in ('pending', 'running'):
                return False
            self._tasks.pop(task_id, None)
            self._futures.pop(task_id, None)
            logger.info(f"Task {task_id} deleted")
            return True

    def cancel_task(self, task_id: str, owner: Optional[str] = None) -> bool:
        """取消正在运行或等待中的任务，保留在队列中，状态变为 cancelled"""
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return False
            if owner is not None and task.owner != owner:
                return False
            if task.status not in ('pending', 'running'):
                return False
            task.cancelled = True
            task.status = 'cancelled'
            task.progress_message = '已取消'
            task.completed_at = time.time()
            # 尝试取消 future (仅对尚未开始执行的 future 有效)
            future = self._futures.get(task_id)
            if future and not future.done():
                future.cancel()
            self._futures.pop(task_id, None)
            logger.info(f"Task {task_id} cancelled (kept in queue)")
            return True

    def _check_timeout(self, task: TaskInfo):
        """检测任务是否超时 (调用方需持有锁)
        
        超时优先级: 任务级 timeout_seconds > 全局 _timeout_seconds
        """
        if task.status == 'running' and task.started_at:
            elapsed = time.time() - task.started_at
            limit = task.timeout_seconds if task.timeout_seconds is not None else self._timeout_seconds
            if elapsed > limit:
                task.status = 'timeout'
                task.error = f'任务超时 ({elapsed:.0f}s > {limit:.0f}s)'
                task.completed_at = time.time()
                logger.warning(f"Task {task.task_id} timed out ({elapsed:.0f}s > {limit:.0f}s)")
                # 尝试取消 future (可能无效如果已在运行)
                future = self._futures.get(task.task_id)
                if future:
                    future.cancel()

    def _cleanup_completed(self):
        """清理超时的已完成任务 (调用方需持有锁, 保留1小时内的任务)"""
        now = time.time()
        ttl = self._completed_task_ttl
        expired = [
            t for t in self._tasks.values()
            if t.status in ('completed', 'failed', 'timeout', 'cancelled')
            and t.completed_at and (now - t.completed_at) > ttl
        ]
        for t in expired:
            self._tasks.pop(t.task_id, None)
            self._futures.pop(t.task_id, None)
            logger.info(f"Auto-cleaned expired task (>{ttl}s): {t.task_id}")

    def shutdown(self):
        """关闭线程池"""
        self._executor.shutdown(wait=False)
        logger.info("TaskManager shutdown")
