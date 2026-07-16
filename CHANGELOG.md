# 更新日志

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
