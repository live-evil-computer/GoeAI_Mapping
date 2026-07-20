# GeoAI 水稻遥感制图系统 — 技术架构文档

## 一、系统总览

### 1.1 定位与目标

GeoAI Rice Mapping 是一个面向水稻遥感的端到端智能制图系统，集成了卫星影像获取、深度学习推理、人机交互标注与主动学习训练四大能力。系统基于 Google Earth Engine (GEE) 海量遥感数据目录，结合 PyTorch 深度学习引擎，提供从"画个圈就能预测"到"标注-训练-再标注-再训练"的完整闭环。

### 1.2 技术栈

| 层次 | 选型 | 用途 |
|------|------|------|
| 后端框架 | FastAPI (Python 3.11) | REST API + 异步任务调度 |
| 地理计算 | Google Earth Engine Python API | 遥感数据获取与预处理 |
| 深度学习 | PyTorch 2.5.1 + CUDA 12.1 | 模型训练与推理 |
| 前端地图 | Leaflet.js + Leaflet Draw | 交互式 ROI 绘制与结果可视化 |
| 存储 | SQLite + GeoTIFF | 元数据与栅格数据持久化 |
| 部署 | Docker + Cloud Run | 云端一键部署 |

---

## 二、整体架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                          前端 (Static Web)                          │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────────────────┐ │
│  │ index.html   │  │training.html │  │ js/app.js  + training.js │ │
│  │ (预测模式)    │  │ (训练模式)    │  │ css/style.css             │ │
│  └──────┬───────┘  └──────┬───────┘  └───────────┬───────────────┘ │
└─────────┼─────────────────┼──────────────────────┼─────────────────┘
          │       HTTP REST API (127.0.0.1:8000)   │
          ▼                 ▼                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     FastAPI 后端 (main.py)                           │
│                                                                     │
│  ┌──────────────────────┐  ┌────────────────────────────────┐      │
│  │   /api/predict/*     │  │   /api/training/*              │      │
│  │   /api/fetch-imagery │  │   /api/tasks/*                 │      │
│  │   /api/storage/*     │  │   /api/models/*                │      │
│  │   /api/cache/*       │  │   /api/health                  │      │
│  └──────────┬───────────┘  └──────────────┬─────────────────┘      │
└─────────────┼──────────────────────────────┼────────────────────────┘
              │                              │
              ▼                              ▼
┌─────────────────────────┐  ┌───────────────────────────────────────┐
│   异步任务队列           │  │         服务层 Services               │
│   (TaskManager)         │  │                                       │
│   ThreadPoolExecutor    │  │  ┌──────────────┐ ┌────────────────┐  │
│   + 超时检测             │  │  │gee_service   │ │prediction_     │  │
│   + 进度回调             │  │  │GEE数据获取    │ │service         │  │
│                         │  │  │下载/缓存/网格  │ │预测编排/可视化  │  │
│                         │  │  └──────────────┘ └────────────────┘  │
│                         │  │  ┌──────────────┐ ┌────────────────┐  │
│                         │  │  │gee_training  │ │storage_service │  │
│                         │  │  │TriMask-RVW   │ │预测结果持久化   │  │
│                         │  │  │多源光学合成    │ │SQLite+TIF管理   │  │
│                         │  │  └──────────────┘ └────────────────┘  │
│                         │  │  ┌──────────────┐ ┌────────────────┐  │
│                         │  │  │cache_service │ │training/       │  │
│                         │  │  │Patch网格缓存  │ │数据集/训练引擎  │  │
│                         │  │  │SQLite+GeoTIFF│ │AP-UDL管线      │  │
│                         │  │  └──────────────┘ └────────────────┘  │
└─────────────────────────┘  └───────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      外部依赖层                                      │
│                                                                     │
│  Google Earth Engine ──── HTTP 代理 (127.0.0.1:1099) ──── Hong Kong │
│  (Sentinel-2 / Landsat / HLS / Satellite Embedding)                 │
│                                                                     │
│  CUDA 12.1 (RTX 3060)             本地文件系统                       │
│  └─ PyTorch 推理/训练               ├─ backend/cache/            │
│                                     ├─ backend/storage/           │
│                                     ├─ backend/weights/           │
│                                     └─ backend/training_data/     │
└─────────────────────────────────────────────────────────────────────┘
```

### 2.1 架构分层

| 层 | 职责 | 关键设计 |
|----|------|---------|
| **路由层** | HTTP 端点定义、请求校验 | Pydantic 模型严格校验输入 |
| **服务层** | 业务逻辑编排 | 纯函数式设计，无状态副作用 |
| **模型层** | DL 推理/训练 | 架构注册表 + 全局缓存，支持热切换 |
| **数据层** | GEE 远程数据 + 本地存储 | 两级缓存（SQLite + GeoTIFF） |
| **异步层** | 耗时任务调度 | ThreadPoolExecutor + 进度回调 |

---

## 三、核心数据流

### 3.1 预测模式流程

```
用户绘制 ROI (Leaflet Draw)
       │
       ▼
  POST /api/fetch-imagery ───────────────┐
       │                                   │
       ▼                                   ▼
  fetch_embedding_rgb()            fetch_embedding_imagery()
  (3 波段 RGB 预览, ~6s)            (完整 64 波段下载)
       │                                   │
       ▼                                   ▼
  RGB 叠加到地图 ───────────┐     PatchGrid 计算覆盖 patches
                             │           │
                             │           ▼
                             │     PatchCache 检查本地
                             │     命中? ───→ YES → 读取 TIF
                             │       │ NO
                             │       ▼
                             │  GEE computePixels 下载
                             │  NPY → 拼接到 ROI 边界
                             │       │
                             │       ▼
                             │  Cache 保存 GeoTIFF
                             │       │
                             └──→ ──┘
                                     │
                                     ▼
                              POST /api/predict
                                     │
                                     ▼
                            predict_from_array()
                            load_model() 加载 UNet
                            run_inference() 滑动窗口推理
                            (256×256, stride=128, 重叠平均)
                                     │
                                     ▼
                            prob_map → 热力图 / 二值图
                            Base64 PNG → 前端叠加到地图
                                     │
                                     ▼
                            POST /api/storage/save
                            StorageService → SQLite + GeoTIFF
```

### 3.2 训练模式流程

```
用户绘制 ROI → 选择卫星源 → 设置移栽期
       │
       ▼
  POST /api/training/prepare-data (异步)
       │
       ▼  TaskManager.submit()
  ┌──────────────────────────────────────────┐
  │ 1. 多源光学影像合成                       │
  │    Sentinel-2 / Landsat 8/9 / HLS S30    │
  │    → 波段统一映射 → 去云 → 中值合成       │
  │                                          │
  │ 2. TriMask-RVW 伪标签生成                │
  │    RGB → CIE xy 色度空间                  │
  │    → 三次曲线决策边界 + NDVI/NDWI         │
  │    → 三类标签: 0/1/2 (不确定)             │
  │                                          │
  │ 3. Embedding V1 64 波段下载              │
  │    GEE computePixels → 256×256 patches   │
  │                                          │
  │ 4. 256×256 切分存储                      │
  │    image_*.tif + label_*.tif → GeoTIFF   │
  │    datasets.json 自动注册                │
  └──────────────────────────────────────────┘
       │
       ▼
  POST /api/training/start (异步)
       │
       ▼  run_apudl_pipeline()
  ┌──────────────────────────────────────────────┐
  │ Round 1:                                      │
  │   加载 TriMask 原始伪标签 → 训练 7 epochs     │
  │   ↓                                           │
  │ LabelRefiner.update():                        │
  │   规则1: 水稻低置信 → 不确定 (class=1→2)      │
  │   规则2: 不确定高置信 → 水稻/非水稻 (2→1/0)   │
  │   规则3: 非水稻高置信 → 不确定 (0→2)          │
  │   ↓                                           │
  │ Round 2+: 用更新后的伪标签继续训练             │
  │   ... (支持多轮迭代)                            │
  │   ↓                                           │
  │ 最终 round: 保存权重 + GT 评估                 │
  └──────────────────────────────────────────────┘
```

---

## 四、关键技术实现

### 4.1 异步任务队列系统

系统所有耗时操作（GEE 下载、模型推理、训练数据生成、模型训练）均通过异步任务队列统一管理。

**核心设计** (`task_manager.py`):

```
TaskManager
  ├── max_workers=2 (限制并发，避免 GEE 限流)
  ├── 任务超时检测 (按任务类型独立设置)
  │   ├── 伪标签预览 → 600s
  │   ├── 训练数据准备 → 3600s (1 小时)
  │   └── 模型训练 → 7200s (2 小时)
  ├── 健康检查 (自动清理超时/僵尸任务)
  ├── 进度回调 (task.progress: 0-100)
  └── 任务状态: pending → running → completed/failed/timeout
```

**技术创新点：**

- **按任务类型独立超时**：针对不同耗时操作设置差异化超时，避免"一刀切"导致正常大任务被误杀
- **运行时进度反馈**：`download_patch` 等操作实时更新 `task.progress`（如 "12/45 patches"），前端可直接显示进度条
- **Patch 级超时保护**：单个 patch 下载设置 250s 独立超时，超时自动跳过并继续下一个，不影响整体任务

### 4.2 TriMask-RVW 伪标签生成算法

这是系统的核心算法创新之一，基于水稻移栽期的独特光谱特征自动生成训练伪标签。

**算法流程** (`gee_training.py`):

```
                     ┌─────────────┐
                     │ 多源光学影像   │
                     │ S2/L8/L9/HLS │
                     └──────┬──────┘
                            │ 波段统一映射 + 去云 + 中值合成
                            ▼
                    ┌──────────────┐
                    │ 6 波段合成影像  │
                    │ BLUE/GREEN/RED│
                    │ NIR/SWIR1/SWIR2│
                    └──────┬───────┘
                            │
              ┌─────────────┼─────────────┐
              ▼             ▼             ▼
       ┌──────────┐  ┌──────────┐  ┌──────────┐
       │ CIE xy    │  │ NDVI     │  │ NDWI     │
       │ 色度空间   │  │ 生理约束   │  │ 水文约束  │
       │ R=SWIR1   │  │ 0.0~0.40 │  │ -0.38~   │
       │ G=NIR     │  │          │  │ -0.05    │
       │ B=Red     │  │          │  │          │
       └─────┬─────┘  └─────┬────┘  └─────┬────┘
             │              └──┬──┘        │
             │            ┌────┴────┐      │
             │            │ 双约束   │      │
             ▼            └────────┘      ▼
       ┌────────────────────────────────────┐
       │        三次曲线决策边界              │
       │  y = 282.82x³ - 227.06x² + 60.62x │
       │  - 5.04                           │
       │                                    │
       │  ├─ 内边界 (tight): ±10%          │
       │  ├─ 外边界 (relax): ±15%          │
       │  └─ 三层区域: A/B/Outside         │
       └────────────────┬───────────────────┘
                        │
                        ▼
       ┌────────────────────────────────────┐
       │        三类伪标签 (TriMask_RVW)     │
       │                                    │
       │  0 = 非水稻  │  1 = 水稻  │  2 = 不确定 │
       │  (背景)      │  (目标)    │  (忽略)    │
       │              │           │           │
       │ A区+双约束   │ B区+双约束 │ A区缺约束  │
       │  → 水稻      │  → 水稻   │  B区单约束  │
       │              │           │  → 不确定   │
       └────────────────────────────────────┘
```

**设计原理：**

水稻在移栽期（插秧后约 2-4 周）呈现独特的光谱特征：秧苗尚小，水体背景占主导，导致 SWIR1 反射率较低、NIR 反射率中等、Red 反射率较高。这种特征在 CIE xy 色度空间中形成特定的聚类区域。算法通过三次曲线拟合决策边界（从训练数据经验导出的系数），结合 NDVI（区分植被 vs 非植被）和 NDWI（区分水体 vs 非水体）的生理-水文双重约束，实现高精度的自动标注。

**与同类方法对比优势：**

| 维度 | 传统阈值法 | 本系统 TriMask-RVW |
|------|-----------|-------------------|
| 特征空间 | 单波段/指数阈值 | CIE xy 色度空间 + 双约束 |
| 边界形式 | 固定阈值 | 三次曲线（更贴合自然分布） |
| 标签类型 | 二值 | 三类（含不确定） |
| 多源适应性 | 需逐个调参 | 统一映射，自动适应 |
| 迁移性 | 区域专用 | 跨区域泛化能力 |

### 4.3 AP-UDL 多轮自训练引擎

AP-UDL (Adaptive Pseudo-labeling with Uncertainty-Driven Label refinement) 是本系统的核心训练算法创新。

**算法框架** (`trainer.py` + `label_refiner.py`):

```
输入: 带噪伪标签集 D = {(x_i, ỹ_i)}, ỹ_i ∈ {0, 1, 2}
      2 = 不确定 (Uncertain), 训练时 loss = 0

for round = 1 to R:
    // 阶段 1: 模型训练
    θ_r = Train(D, θ_{r-1})  // 用 BCEWithLogitsLoss, ignore class=2

    // 阶段 2: 标签精炼 (除最后一轮)
    for each patch in D:
        p_i = σ(f_θ(x_i)[1])   // 水稻概率 (sigmoid)
        logits = model(x_i)
        p_rice = sigmoid(logits[1])

        // 规则 1: 水稻低置信 → 不确定
        if ỹ_i == 1 and p_rice < P7(水稻类) and p_rice < 0.2:
            ỹ_i = 2

        // 规则 2: 不确定高置信 → 水稻/非水稻
        if ỹ_i == 2:
            if p_rice > P93(不确定类) and p_rice > 0.8:
                ỹ_i = 1
            if p_rice < P7(不确定类) and p_rice < 0.2:
                ỹ_i = 0

        // 规则 3: 非水稻高置信 → 不确定
        if ỹ_i == 0 and p_rice > P93(非水稻类) and p_rice > 0.85:
            ỹ_i = 2

输出: θ_R (最终模型权重)
```

**核心创新点：**

| 特性 | 说明 |
|------|------|
| **动态百分位阈值** | 每轮根据当前类内概率分布动态计算 P7/P93，非固定阈值，自适应模型能力提升 |
| **软约束级联** | 三条更新规则构成层级结构：降低噪声 → 注入新信号 → 回吐噪声，形成自洽循环 |
| **非对称信息流** | 水稻→不确定是"降级"（双条件），非水稻→不确定是"升级"（单条件），反映先验偏置 |
| **不确定类隔离** | class=2 不参与 loss 计算，避免噪声传播，同时作为"缓冲区"吸收边界样本 |

**训练器设计细节：**

```python
# BCEWithLogitsLoss + 正样本加权 (rice:bg = 1.0:0.3)
loss = (criterion(preds, binary_lbls) * weights * valid_mask).sum()
       / (valid_mask.sum() + 1e-6)

# valid_mask: label != 2 的位置为 1, 否则为 0
# weights:    label == 1 (水稻) 的位置 × 1.0
#             label != 1 的位置 × 0.3
```

### 4.4 智能 Patch 缓存系统

**设计动机**：Satellite Embedding V1 每个 patch 下载需要 45-67 秒（64 波段 × 256×256）。用户在不同 ROI 间切换预测时，大量 patch 是重叠的。缓存系统避免重复下载，将平均响应时间从分钟级降至秒级。

**架构** (`cache_service.py`):

```
PatchGrid (经纬度 → 网格坐标)
  ├── PATCH_DEG = 256 × (30/111320) ≈ 0.069°
  ├── col = floor(lon / PATCH_DEG)
  └── row = floor(lat / PATCH_DEG)

PatchCache (缓存管理器)
  ├── 存储: GeoTIFF (backend/cache/) + SQLite (meta.db)
  ├── key: "{col}_{row}_{year}" (全局唯一)
  ├── 查询: 计算 ROI 覆盖的所有 patch_id → 查 SQLite
  └── 策略: 缺失即下载，下载即缓存，永不主动清理

download_patch() 流程:
  1. GEE.computePixels({expression, fileFormat: 'NPY', grid})
  2. NPY 结构化数组 → numpy (C, H, W) float32
  3. 检查实际尺寸，补齐到 256×256 (边缘不完整时 reflect padding)
  4. 存入 SQLite + 写入 GeoTIFF

ROI 拼接 (fetch_embedding_imagery):
  1. 计算 ROI 边界 → 覆盖的行列范围
  2. 查缓存获取每个 patch 的 GeoTIFF
  3. 缺失 patch 走 download_patch
  4. 按空间位置拼接 → 裁剪到 ROI 精确边界
```

### 4.5 模型架构注册表与热切换

系统支持在运行时动态切换模型架构和权重，无需重启服务。

**设计** (`registry.py` + `inference.py`):

```python
# 装饰器注册架构
@register_architecture("unet")
class UNet(nn.Module): ...

@register_architecture("deeplabv3")
class DeepLabV3Plus(nn.Module): ...

# 运行时：扫描 weights/ 目录
def scan_architectures():
    # weights/unet/xxx.pth → arch=unet
    # weights/deeplabv3/xxx.pth → arch=deeplabv3

# 模型缓存 (全局 dict, key = "arch|weight")
_model_cache: Dict[str, nn.Module] = {}

# 前端 API 切换
POST /api/models/select → select_model("deeplabv3", "best.pth")
```

**支持架构：**

| 架构 | 参数量 | 适用场景 |
|------|--------|---------|
| UNet | ~31M | 通用场景，默认架构 |
| DeepLabV3+ | ~12M | 轻量化部署，边缘设备 |

### 4.6 滑动窗口推理策略

针对 30m 分辨率下任意尺寸 ROI 的预测需求，系统实现了重叠滑动窗口推理。

**关键设计** (`inference.py`):

```python
def run_inference(model, image_array, patch_size=256, stride=128):
    # 1. 自动补齐到 patch_size (reflect padding)
    if h < patch_size or w < patch_size:
        image_array = np.pad(..., mode='reflect')

    # 2. 生成滑动窗口起始点 (确保覆盖右下)
    def _calc_starts(size, p_size, s):
        starts = list(range(0, size - p_size + 1, s))
        if starts[-1] != size - p_size:
            starts.append(size - p_size)  # 保证边界
        return starts

    # 3. 累积 + 重叠取平均
    prob_map = np.zeros((h, w))
    count_map = np.zeros((h, w))
    for r in row_starts:
        for c in col_starts:
            pred = model(img_patch)  # shape: (1, 2, 256, 256)
            prob_map[r:r+256, c:c+256] += 水稻概率
            count_map[r:r+256, c:c+256] += 1
    prob_map /= count_map  # 重叠区域平均

    # 4. 裁剪到原始尺寸
    return prob_map[:orig_h, :orig_w]
```

**创新点：**

- **边界覆盖保证**：当最后一行/列滑窗未覆盖边缘时，自动对齐到边界，避免任何像素被遗漏
- **重叠平均**：stride=128 使每个像素被推理 2-4 次，重叠区域取平均，消除边缘效应
- **零填充保护**：`count_map[count_map == 0] = 1` 防止除零

---

## 五、前端架构

### 5.1 页面结构

```
frontend/
├── index.html           # 预测模式 (主页面)
│   ├── 左侧操作面板: ROI 绘制 / 年份选择 / 模型选择 / 预测 / 存储管理
│   ├── 右侧图层面板: 底图 / RGB / 热力图 / 二值图
│   └── 全屏 Leaflet 地图
│
├── training.html        # 训练模式
│   ├── ROI 绘制面板: 训练区域选择
│   ├── 数据准备区: 卫星源 / 移栽期 / 参数设置 / 伪标签预览
│   └── 模型训练区: 数据集选择 / 超参数 / 进度 / 指标
│
├── css/style.css        # GEE 风格深色主题 (974 行)
│   ├── 深色导航栏 #1a2332, 绿色主题 #2e7d32
│   ├── 响应式折叠面板 / 任务列表 / 进度条 / 加载遮罩
│   └── Leaflet 控件覆盖样式
│
└── js/
    ├── app.js           # 预测模式逻辑 (1288 行)
    └── training.js      # 训练模式逻辑 (653 行)
```

### 5.2 前后端交互模式

```
前端操作                  HTTP 请求                    后端处理
─────────               ──────────                   ────────
绘制 ROI                 POST /api/fetch-imagery      GEE 下载 64 波段
点击"RGB 预览"            POST /api/fetch-imagery      GEE 下载 3 波段
点击"预测"               POST /api/predict            模型推理 → 概率图
调节阈值滑块              POST /api/update-threshold   从缓存概率图重新二值化
切换模型                 POST /api/models/select      热切换缓存模型
保存结果                 POST /api/storage/save       写入 SQLite + TIF
训练数据准备              POST /api/training/         光学合成 → TriMask → 256×256
                         prepare-data
开始训练                 POST /api/training/start     AP-UDL 多轮自训练
轮询任务状态              GET /api/tasks/{id}          获取进度 + 结果
```

**关键设计：非阻塞阈值调节**

```javascript
// 前端: throttle 防抖 + 独立 POST
let thresholdTimer = null;
thresholdSlider.addEventListener('input', function(e) {
    clearTimeout(thresholdTimer);
    thresholdTimer = setTimeout(() => {
        fetch('/api/update-threshold', {  // 非阻塞
            method: 'POST',
            body: JSON.stringify({ threshold: e.target.value })
        }).then(res => res.json()).then(data => {
            updateBinaryLayer(data.binary_image);  // 仅更新二值图层
        });
    }, 150);  // 150ms 防抖
});
```

---

## 六、数据存储设计

### 6.1 文件系统

```
backend/
├── weights/                          # 模型权重
│   ├── unet64_round1.pth             # 训练产出
│   └── unet/
│       ├── unet64_V1_round7.pth      # V1 预训练
│       └── unet64_V3_round7.pth      # V3 预训练 (默认)
│
├── cache/                            # Embedding 缓存
│   ├── meta.db                       # SQLite 元数据
│   └── p_1_1_2024.tif               # {col}_{row}_{year}.tif
│
├── storage/                          # 预测结果存储
│   ├── predictions.db                # SQLite 预测记录
│   └── pred_20240715_143022.tif      # 分类图 + 叠加图
│
└── training_data/                    # 训练数据
    ├── datasets.json                 # 数据集注册表
    ├── {name}_image_patches/         # 训练影像 patches
    │   ├── image_0000.tif
    │   └── image_0020.tif (64 波段, 256×256)
    ├── {name}_label_patches/         # 原始伪标签 patches
    │   ├── label_0000.tif
    │   └── label_0020.tif (3 类)
    └── _label_pseudo/                # AP-UDL 更新后标签
```

### 6.2 SQLite 模式

```sql
-- cache/meta.db
CREATE TABLE patches (
    patch_id    TEXT PRIMARY KEY,   -- "{col}_{row}_{year}"
    col         INTEGER,
    row         INTEGER,
    year        INTEGER,
    west        REAL,
    south       REAL,
    east        REAL,
    north       REAL,
    file_path   TEXT,
    downloaded_at TEXT
);

-- storage/predictions.db
CREATE TABLE predictions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT,
    geojson     TEXT,                -- 原始 ROI
    bounds      TEXT,                -- [west, south, east, north]
    threshold   REAL,
    stats       TEXT,                -- JSON: {rice_pixels, total, ...}
    created_at  TEXT,
    tif_path    TEXT,                -- 分类图路径
    overlay_path TEXT,               -- RGBA 叠加图路径
    year        INTEGER
);
```

### 6.3 数据集注册表 (`datasets.json`)

```json
{
  "CA64": {
    "year": 0,
    "sources": [],
    "training_image": "EMBEDDING_V1",
    "date_start": "",
    "date_end": "",
    "num_patches": 21,
    "file_size_mb": 0,
    "created_at": "2026-07-17 11:40:14"
  }
}
```

> 注册表与磁盘目录**自动双向同步**：新目录自动注册，已删除目录自动注销，无需手动维护。

---

## 七、部署架构

### 7.1 本地部署

```bash
# 启动脚本 start.bat
@echo off
cd /d "d:\trae\geoai\summer-project\backend"
set HTTPS_PROXY=http://127.0.0.1:1099    # GEE 代理 (香港节点)
set HTTP_PROXY=http://127.0.0.1:1099
..\venv\Scripts\uvicorn.exe main:app --host 127.0.0.1 --port 8000
```

### 7.2 Docker 部署

```dockerfile
FROM python:3.10-slim
# 安装 GDAL 等系统依赖
# 复制项目 → pip install → 暴露 8000 → 健康检查
```

### 7.3 Cloud Run 部署

```yaml
# cloudbuild.yaml
# 1. Docker build → 2. Push to GCR
# 3. Deploy to Cloud Run (2 CPU, 4Gi RAM)
# 4. GEE 凭证通过 Secret Manager 注入
```

---

## 八、技术创新总结

| 编号 | 创新点 | 技术层级 | 创新类型 |
|------|--------|---------|---------|
| 1 | **TriMask-RVW 算法**：CIE xy 色度空间 + 三次曲线决策边界 + 生理-水文双约束的伪标签生成 | 算法 | 方法创新 |
| 2 | **AP-UDL 引擎**：多轮自训练 + 动态百分位阈值 + 非对称信息流 + 不确定类隔离 | 算法 | 组合创新 |
| 3 | **混合推理管线**：重叠滑动窗口 + 边界覆盖保证 + 重叠平均消除边缘效应 | 工程 | 工程创新 |
| 4 | **智能 Patch 缓存**：经纬度网格化 + SQLite+GeoTIFF 二级缓存 + 增量下载 | 工程 | 工程创新 |
| 5 | **异步任务超时体系**：按任务类型独立超时 + Patch 级超时保护 + 实时进度反馈 | 工程 | 工程优化 |
| 6 | **多源光学同步**：4 种传感器 (S2/L8/L9/HLS) 统一波段映射 + 去云 + 中值合成 | 工程 | 集成创新 |
| 7 | **模型热切换**：架构注册表 + 全局缓存 + 运行时无缝切换 | 工程 | 工程优化 |
| 8 | **数据集双向同步**：磁盘目录和注册表自动对齐，支持手工操作后的自动发现/清除 | 工程 | 体验优化 |
| 9 | **非阻塞阈值调节**：前端 throttle 防抖 + 独立 API + 仅更新二值图层 | 架构 | 体验优化 |

---

## 九、局限与后续方向

### 当前局限

1. **训练数据量不足**：CA64 仅 21 个 patch，2024_CAS 仅 1 个 patch，模型训练效果受限
2. **GEE 下载速度瓶颈**：每个 64 波段 patch 下载需 45-67s，大区域预测延迟较高
3. **单机部署**：暂不支持分布式训练/推理
4. **单一 Embedding 源**：训练数据仅使用 Satellite Embedding V1，未探索 Sentinel-1 SAR 等其他源

### 后续方向

1. **多源融合**：引入 Sentinel-1 SAR（穿透云层）、气象数据等辅助模态
2. **时序建模**：利用 Embedding 的年度时序特征，使用 LSTM/Transformer 替代单帧 UNet
3. **主动学习闭环**：用户可在预测结果中"修正"错误像素，自动加入训练集
4. **分布式支持**：Ray 分布式训练 + GEE batch export 加速大区域处理
5. **边缘端部署**：ONNX/TensorRT 模型导出，支持无人机/移动端实时推理
