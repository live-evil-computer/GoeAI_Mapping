# 更新日志

## V2.3 — AP-UDL 多轮自训练引擎

### 新增功能

**模型训练引擎**
- 新增 `backend/training/trainer.py`：完整 UNet 训练器 + AP-UDL 多轮自训练主流程
  - UNet 架构 (Encoder: 64→128→256→512→1024, Decoder: 512→256→128→64) 与预测模型对齐
  - 支持 GPU (CUDA) / CPU 自动切换
  - BCEWithLogitsLoss + 正样本加权 (1.0:0.3) + 忽略不确定类 (class=2)
  - 每轮训练后自动保存最佳模型（基于验证集 F1）
- 新增 `backend/training/dataset.py`：训练数据集加载模块
  - 扫描 patch 目录自动匹配 image/label 对
  - train/val/test 智能划分，处理 n≤1 的边缘情况
- 新增 `backend/training/label_refiner.py`：置信度驱动的伪标签更新
  - 水稻 (class=1) 低置信 → 不确定 (class=2)
  - 不确定 (class=2) 高置信 → 水稻/非水稻
  - 非水稻 (class=0) 高置信 → 不确定 (class=2)
  - 基于百分位阈值 (P7/P93) 动态调整

**两种训练模式**
- **从头训练 (scratch)**：使用随机初始化权重，从零开始训练
- **微调 (finetune)**：加载预训练权重（如 `unet64_V1_round7.pth`），继续训练适应新数据

**训练 API**
- `GET /api/training/models` — 列出可用预训练权重
- `POST /api/training/start` — 启动异步训练任务（支持 rounds/epochs/batch_size/lr 等参数）
- `POST /api/training/cancel/{task_id}` — 取消运行中的训练任务

**前端训练控制面板**
- 训练数据选择、模型架构、训练模式、基础权重选择
- 超参数配置（轮数/epochs/batch_size/学习率）
- 异步进度显示（当前轮次、loss、F1 指标）
- 训练完成后自动显示结果摘要

### 增强优化
- **按任务类型独立超时**：伪标签预览 600s / 训练数据准备 3600s / 模型训练 7200s，避免大任务被全局 300s 超时误杀
- **Patch 级超时保护**：单个 patch 下载设置 250s 超时，超时自动跳过继续下载下一个，不影响整体任务
- **数据集自动同步**：`list_datasets()` 自动扫描 `training_data/` 目录，新增/删除数据集自动注册/注销，无需手动维护
- **状态栏精简**：已准备数据集仅显示 `N patches`，去掉文件大小等无用信息

### Bug 修复
- 修复 numpy float64/int64 类型导致 `/api/tasks` 端点 500 错误（JSON 序列化失败）
- 修复 `split_patches` 在数据集仅 1 个 patch 时的分割报错
- 修复训练进度回调中标签统计的 JSON 序列化兼容性

### 修改文件

| 文件 | 改动 |
|------|------|
| `backend/training/trainer.py` | 新增 — UNet 训练器 + AP-UDL 多轮自训练 |
| `backend/training/dataset.py` | 新增 — 训练数据集加载与划分 |
| `backend/training/label_refiner.py` | 新增 — 伪标签置信度更新 |
| `backend/main.py` | 新增训练 API 端点 + 任务级超时配置 |
| `backend/services/task_manager.py` | 新增 `training` 任务类型 + 独立超时支持 |
| `backend/training/data_prep.py` | 数据集自动同步 + 状态统计修正 |
| `frontend/training.html` | 新增训练控制面板 UI + 数据集列表精简 |
| `frontend/js/training.js` | 新增训练交互逻辑 |
| `TECH_ARCHITECTURE.md` | 新增 — 完整技术架构文档 |
| `CHANGELOG.md` | V2.3 更新日志 |

### 使用方式

1. 准备训练数据（V2.2 数据管线）
2. 进入训练模式页面 `http://127.0.0.1:8000/training`
3. 选择数据集 → 配置超参数 → 点击"开始训练"
4. 实时查看进度和指标，训练完成后模型保存至 `backend/weights/`
5. 微调模式：选择 `unet64_V*_round7.pth` 作为基础权重

---

## V2.2 — 训练模式（数据准备阶段）

### 新增功能

**训练模式（数据管线）**
- 全新训练页面 `frontend/training.html`，与预测模式独立运行、互不干扰
- 支持绘制 ROI → 选择光学卫星源 + 水稻移栽期 → 预览 TriMask-RVW 伪标签 → 下载训练数据
- 所有操作均走异步任务队列，可并行执行多个任务并实时查看进度

**TriMask-RVW 伪标签生成**
- 新增 `backend/services/gee_training.py`，将 JS 版 TriMask-RVW 算法完整移植到 Python GEE API
- 支持多卫星源光学影像自动去云 + 波段名统一映射：Sentinel-2 / Landsat 8 / Landsat 9 / HLSS30
- CIE xy 色度空间 + 三次曲线决策边界 + NDVI/NDWI 生理—水文约束
- 三类标签输出：非水稻(0) / 水稻(1) / 不确定(2)

**训练数据 Patches**
- 新增 `backend/training/data_prep.py`：完整管线（生成标签 → 下载 Embedding → 256x256 切分 → 过滤 → GeoTIFF 存储）
- 数据格式与 `py代码.txt`（AP-UDL 训练脚本）完全对齐
- 自动过滤 NaN、全零、255 无效值及边缘不完整 patch
- 诊断日志精确报告每个过滤条件跳过的 patch 数量

**预测模式优化**
- 热力图和二元分类图层完全独立，不再互相覆盖
- 阈值调整为非阻塞模式（去掉全屏遮罩，静默更新）

### 修改文件

| 文件 | 改动 |
|------|------|
| `backend/services/gee_training.py` | 新增 — GEE 训练数据生成模块 |
| `backend/training/__init__.py` | 新增 — 模块初始化 |
| `backend/training/data_prep.py` | 新增 — 数据管线（下载+切分+存储） |
| `frontend/training.html` | 新增 — 训练模式页面 |
| `frontend/js/training.js` | 新增 — 训练模式 JS |
| `backend/main.py` | 新增训练 API 端点 + `/training` 路由 |
| `backend/services/task_manager.py` | 新增 `training_data_gen` / `training_label_preview` 任务类型 |
| `frontend/js/app.js` | 图层分离 + 非阻塞阈值调节 |
| `frontend/index.html` | 阈值标签旁加 spinner |
| `.gitignore` | 保留训练数据目录结构，排除 patch 文件 |
| `CHANGELOG.md` | 新增 |

### 目录结构

```
training_data/
  datasets.json               # 数据集注册表
  {名字}_image_patches/       # 训练影像 patch (GeoTIFF, 256x256, 64波段)
  {名字}_label_patches/       # TriMask-RVW 伪标签 patch (GeoTIFF, 256x256)
  {名字}_label_pseudo/        # 训练中更新伪标签 (预留)
```

### 使用方式

1. 双击 `start.bat` 启动服务器
2. 浏览器打开 `http://127.0.0.1:8000/training` 进入训练模式
3. 绘制 ROI → 选择参数 → 预览伪标签 → 下载训练数据
4. 预测模式：`http://127.0.0.1:8000/`

### 注意事项

- 光学影像（Sentinel-2/Landsat/HLSS30）仅用于 TriMask-RVW，不存储到本地
- 训练影像当前仅支持 Satellite Embedding V1
- 下载的 patch 文件（.tif）不上传 Git，队友需自行运行数据准备流程
- 需要 `.env` 中配置 `SERVICE_ACCOUNT_KEY` 才能使用 GEE 功能
