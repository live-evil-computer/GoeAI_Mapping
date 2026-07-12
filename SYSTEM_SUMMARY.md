# GeoAI Rice Mapping - 系统总结文档

## 1. 系统概述

GeoAI Rice Mapping 是一个基于Web的**水稻遥感智能制图系统**，结合了 **Google Earth Engine (GEE)** 卫星嵌入数据和 **U-Net 深度学习模型**，实现端到端的水稻区域自动识别与制图。用户在交互式地图上绘制感兴趣区域 (ROI)，系统自动从GEE获取64维卫星嵌入数据，运行深度学习推理，并将水稻概率预测图叠加在地图上可视化。

## 2. 系统架构

```
┌─────────────────────────────────────────────────────┐
│                   用户浏览器 (前端)                    │
│                                                     │
│  ┌─────────────┐  ┌──────────────┐  ┌───────────┐ │
│  │ Leaflet地图  │  │ ROI绘制工具   │  │ 结果展示   │ │
│  │ (卫星/街道)   │  │ (矩形/多边形)  │  │ (叠加+统计)│ │
│  └──────┬──────┘  └───────┬──────┘  └─────▲─────┘ │
│         │                 │               │        │
│         └─────────┬───────┘               │        │
│                   │ POST /api/predict     │        │
│                   ▼                       │        │
├───────────────────────────────────────────┼────────┤
│              FastAPI 后端 (Cloud Run)       │        │
│                                           │        │
│  ┌──────────────┐    ┌──────────────────┐│        │
│  │ GEE Service   │    │ Prediction Service│        │
│  │               │    │                  ││        │
│  │ 认证 → 获取    │    │ 加载模型 →       ││        │
│  │ Embedding V1  │───▶│ 滑动窗口推理 →   ││        │
│  │ (64波段)      │    │ 概率图 → PNG     │┼────────┘
│ └───────┬───────┘    └────────┬─────────┘│
│         │                     │          │
│         ▼                     ▼          │
│  ┌──────────────────────────────────────┐│
│  │     Google Earth Engine API           ││
│  │     Satellite Embedding V1 (Annual)   ││
│  └──────────────────────────────────────┘│
│         │                     │          │
│         ▼                     ▼          │
│  ┌──────────────┐    ┌──────────────────┐│
│  │ Cloud Storage │    │  Model Weights   ││
│  │ (临时存储)     │    │  (unet64_round7) ││
│  └──────────────┘    └──────────────────┘│
└───────────────────────────────────────────┘
```

## 3. 核心功能

### 3.1 深度学习推理模块
从原始Colab训练代码中提取并重构，形成自包含的推理模块：

| 组件 | 文件 | 功能 |
|------|------|------|
| InferenceConfig | [config.py](file:///d:/Agent_Trae/GeoAI_rice_mapping/backend/model/config.py) | 推理配置 (模型参数、GEE配置、可视化参数) |
| DoubleConv + UNet | [unet.py](file:///d:/Agent_Trae/GeoAI_rice_mapping/backend/model/unet.py) | U-Net模型结构 (64通道输入, 二分类输出) |
| run_inference | [inference.py](file:///d:/Agent_Trae/GeoAI_rice_mapping/backend/model/inference.py) | 滑动窗口推理 (支持NumPy数组/GeoTIFF输入) |

**关键改进:**
- 移除所有训练相关代码 (Trainer, LabelRefiner, DataManager等)
- `run_inference` 重构为接受NumPy数组，无需文件路径依赖
- 支持小影像自动padding，避免尺寸不匹配
- 模型单例缓存，避免重复加载

### 3.2 GEE数据获取服务
- **服务账户认证**: 支持环境变量配置，适用于云端部署
- **Satellite Embedding V1**: 获取64维年度卫星嵌入数据
- **格式转换**: 将GEE影像转换为NumPy数组 `(64, H, W)`
- **尺寸限制**: 自动限制最大4096像元，防止内存溢出
- **备选方案**: `sampleRectangle`失败时自动降级为`getDownloadURL`分块下载

### 3.3 后端API服务 (FastAPI)

| 端点 | 方法 | 功能 |
|------|------|------|
| `/api/health` | GET | 健康检查 |
| `/api/fetch-imagery` | POST | GEE数据获取 (接收ROI坐标, 返回影像信息) |
| `/api/predict` | POST | 完整预测 (GEE获取 + 模型推理 + 可视化) |
| `/api/predict-from-file` | POST | 从上传文件预测 (离线模式) |
| `/api/docs` | GET | Swagger API文档 |

**预测API响应结构:**
- `prediction_image`: Base64编码的PNG概率图
- `bounds`: 影像地理边界 (west/south/east/north)
- `stats`: 统计信息 (水稻像元数、面积、占比、平均概率)

### 3.4 Web前端

- **交互式地图**: Leaflet.js, 支持卫星底图/街道底图切换
- **ROI绘制**: 支持矩形和多边形绘制
- **实时反馈**: 显示ROI坐标、面积信息
- **结果可视化**: 预测概率图作为ImageOverlay叠加在地图上
- **统计面板**: 展示水稻面积、占比等关键指标
- **参数控制**: 可调节概率阈值和数据年份

### 3.5 前后端集成流程

```
1. 用户在地图上绘制ROI → 前端提取GeoJSON坐标
2. 用户点击"开始预测" → POST /api/predict
3. 后端调用GEE → 获取64维Satellite Embedding (NumPy数组)
4. 后端加载UNet模型 → 滑动窗口推理 → 概率图
5. 概率图 → 颜色映射 → PNG → Base64编码
6. 返回Base64图片 + 统计信息 → 前端
7. 前端创建ImageOverlay → 叠加在地图上
8. 显示统计信息 (水稻面积、占比等)
```

## 4. 技术栈

| 层级 | 技术 | 用途 |
|------|------|------|
| 前端 | HTML5 + CSS3 + JavaScript | Web界面 |
| 地图 | Leaflet.js 1.9.4 + Leaflet.Draw | 交互式地图与ROI绘制 |
| UI框架 | Tailwind CSS (CDN) | 快速样式开发 |
| 后端 | FastAPI + Uvicorn | RESTful API服务 |
| 深度学习 | PyTorch 2.1 | UNet模型推理 |
| 遥感数据 | Rasterio + NumPy | GeoTIFF处理与数组操作 |
| 地理数据 | Google Earth Engine Python API | 卫星嵌入数据获取 |
| 图像处理 | Pillow | 概率图→PNG转换 |
| 部署 | Docker + Google Cloud Run | 容器化云端部署 |

## 5. 文件结构

```
GeoAI_rice_mapping/
├── py代码.txt                    # 原始训练代码 (参考)
├── js代码.txt                    # 原始GEE伪标签生成代码 (参考)
│
├── backend/                      # 后端服务
│   ├── model/                     # 深度学习推理模块
│   │   ├── __init__.py            # 模块导出
│   │   ├── config.py              # 推理配置
│   │   ├── unet.py                # U-Net模型定义
│   │   └── inference.py           # 滑动窗口推理逻辑
│   ├── services/                  # 业务服务
│   │   ├── __init__.py
│   │   ├── gee_service.py         # GEE认证与数据获取
│   │   └── prediction_service.py  # 预测编排与可视化
│   ├── main.py                    # FastAPI主应用
│   ├── requirements.txt           # Python依赖
│   └── .env.example               # 环境变量模板
│
├── frontend/                      # Web前端
│   ├── index.html                 # 主页面
│   ├── css/
│   │   └── style.css              # 样式表
│   └── js/
│       └── app.js                 # 前端逻辑
│
├── deployment/                    # 部署配置
│   ├── Dockerfile                 # 容器构建文件
│   ├── cloudbuild.yaml            # GCP Cloud Build配置
│   └── DEPLOYMENT.md              # 部署指南
│
└── SYSTEM_SUMMARY.md              # 本文档
```

## 6. 部署方案

系统设计为完全基于Google Cloud Platform部署：

| 服务 | GCP产品 | 说明 |
|------|---------|------|
| 后端API | Cloud Run | 自动扩缩, 按需计费, 支持GPU |
| 前端 | Cloud Run / Firebase Hosting | 静态文件托管 |
| 模型权重 | Cloud Storage | 持久化存储 |
| GEE认证 | Secret Manager | 安全管理服务账户密钥 |
| CI/CD | Cloud Build | 自动构建与部署 |

详细部署步骤见 [DEPLOYMENT.md](file:///d:/Agent_Trae/GeoAI_rice_mapping/deployment/DEPLOYMENT.md)。

## 7. 原始算法保留

系统完整保留了原始算法的核心逻辑：

- **U-Net架构**: 与训练代码完全一致的模型结构 (64→64→128→256→512→1024 编码器, 对称解码器)
- **滑动窗口推理**: 512×512窗口, 256步长, 重叠区域取平均
- **Softmax概率**: 使用softmax获取水稻类别(class=1)的概率
- **GEE数据源**: 使用与原始GEE JS代码相同的 `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` 数据集
- **30m分辨率**: 与原始代码一致的空间分辨率

## 8. 本地运行指南

### 后端

```bash
cd backend
pip install -r requirements.txt

# 配置环境变量
cp .env.example .env
# 编辑.env填入GEE服务账户信息

# 下载模型权重到 weights/ 目录
# (从Google Drive下载 unet64_round7.pth)

# 启动服务
python main.py
# 访问 http://localhost:8000/api/docs 查看API文档
```

### 前端

```bash
# 方法1: 直接打开 frontend/index.html

# 方法2: 通过后端服务 (已配置静态文件)
# 后端启动后访问 http://localhost:8000/

# 方法3: 使用简单HTTP服务器
cd frontend
python -m http.server 3000
# 访问 http://localhost:3000
```

## 9. 需求达成情况

| 需求 | 状态 | 实现说明 |
|------|------|---------|
| 提取并准备深度学习推理模型 | ✅ | Config/DoubleConv/UNet/run_inference重构为独立模块, 排除所有训练代码 |
| 设置GEE访问 | ✅ | 服务账户认证, Satellite Embedding V1数据获取 |
| 后端API: GEE数据获取 | ✅ | POST /api/fetch-imagery, 接收ROI, 获取64波段嵌入数据 |
| 后端API: 模型推理 | ✅ | POST /api/predict, 加载模型, 滑动窗口推理, Base64返回 |
| Web前端设计与实现 | ✅ | Leaflet.js地图, ROI绘制(矩形/多边形), 结果叠加展示 |
| 前后端集成 | ✅ | Fetch API调用, 完整交互流程, 加载状态, 错误处理 |
| GCP部署方案 | ✅ | Dockerfile + Cloud Build + Cloud Run, 含GPU选项 |

