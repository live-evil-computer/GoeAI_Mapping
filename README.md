# GeoAI Rice Mapping

基于 **Google Earth Engine Satellite Embedding V1 + 深度学习（UNet / DeepLabV3+）** 的水稻遥感智能制图系统。

用户在网页地图上选一块区域，系统自动下载 64 波段嵌入特征、用模型推理出水稻概率分布，并支持实时调节阈值、叠加地图查看、保存与下载分类结果（GeoTIFF）。

> 版权声明：本项目为专有软件，详见 [LICENSE](LICENSE)。

---

## 核心特性

- **4 步引导式制图向导**：选择区域 → 配置模型/年份 → 下载并预测 → 查看/调阈值/保存，步骤自动推进、状态清晰
- **一键示例区域**：内置美国加州 Richvale 水稻区示例（模型训练分布内，水稻识别率约 78%），无需手动绘制即可体验完整流程
- **多模型架构**：支持 UNet、DeepLabV3+，权重按 `backend/weights/{架构}/` 自动发现，前端可切换
- **本地 patch 缓存**：卫星嵌入数据按 256×256 分块缓存到本地（SQLite + GeoTIFF），同一区域重复计算无需重新下载
- **异步任务队列**：预览 / 下载 / 预测均以异步任务执行，支持进度反馈、取消、任务级超时与失败重试
- **实时阈值调整**：预测完成后拖动概率阈值，服务端基于缓存的概率图重新分类，无需重新推理
- **结果持久化**：分类结果可保存为 GeoTIFF 并登记到历史记录，支持回看、重命名、下载
- **登录认证与数据隔离**：HttpOnly Cookie 会话；任务与历史记录按用户隔离
- **训练模块（APD-DL v2.2 · SE-V1）**：TriMask-RVW 先验伪标签（论文 3.1.1 口径） + 候选池 Top-k% 节流 PGPLR 渐进精化 + 校准 $q$ 空间严格无 GT 闭环自训练（含 Cosine LR、分位池隔离、末 K 轮时序稳定性门控与无监督 Li 最小交叉熵阈值）

---

## 系统架构

```
┌────────────────────────────┐
│        浏览器前端           │
│  Leaflet 地图 + 4 步向导 UI │
└─────────────┬──────────────┘
              │ HTTP / Cookie 会话
┌─────────────▼──────────────┐
│      FastAPI 后端           │
│  ┌──────────────────────┐  │
│  │ 认证 / 任务队列 / 存储 │  │
│  ├──────────────────────┤  │
│  │ 预测服务 (滑动窗口推理) │  │
│  ├──────────────────────┤  │
│  │ Patch 缓存 (SQLite+TIFF)│
│  └──────────────────────┘  │
└───────┬───────────┬────────┘
        │           │
┌───────▼─────┐ ┌───▼──────────────┐
│ GEE API      │ │  PyTorch 模型权重 │
│ Satellite    │ │  (CPU 推理)       │
│ Embedding V1 │ └──────────────────┘
└──────────────┘
```

### 预测 Pipeline

1. 前端上传 ROI（GeoJSON Polygon/Rectangle）+ 年份 + 模型
2. 后端按 0.069°×0.069° 网格切分 patch，下载 `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` 64 波段 256×256 GeoTIFF 并缓存
3. 模型以 256×256、步长 128 滑动窗口推理，重叠区域概率取平均，得到整幅概率图
4. 按阈值生成二值分类图（水稻/非水稻），统计水稻像元数、面积、占比等
5. 结果以 PNG 叠加到地图；调阈值时直接对概率图重分类
6. 保存时导出分类 GeoTIFF（0 未预测 / 1 非水稻 / 2 水稻）

---

## 技术栈

| 层次 | 技术 |
|------|------|
| 后端 | Python 3.10+、FastAPI、Uvicorn、Pydantic |
| 深度学习 | PyTorch 2.5（CPU 推理即可） |
| 遥感/地理 | earthengine-api、rasterio、numpy、Pillow |
| 前端 | 原生 HTML/CSS/JS、Leaflet、Leaflet.draw、Leaflet.fullscreen |
| 存储 | SQLite（缓存元数据、任务、用户结果）、GeoTIFF、本地文件 |
| 部署 | Windows 本地脚本、Docker、Google Cloud Run / Cloud Build |

---

## 目录结构

```
GeoAI_rice_mapping/
├── backend/
│   ├── main.py                  # FastAPI 入口：路由、认证中间件、任务编排
│   ├── requirements.txt         # 依赖（版本已锁定）
│   ├── .env.example             # 环境变量模板（复制为 .env 使用）
│   ├── configs/                 # APD-DL v2.2 SE-V1 标准配置 (candidate_topk / legacy_compat)
│   ├── model/                   # 网络结构（unet / UNetV22 / deeplabv3plus）、q 空间校准推理、权重注册表
│   ├── scripts/                 # CLI 工具（train_apd_dl / make_labels / make_patches / make_maps）
│   ├── services/                # GEE 数据、预测、缓存、任务队列、存储、认证服务
│   ├── tests/                   # 无需 GPU/深度学习的纯逻辑单元与闭环端到端测试
│   ├── training/                # APD-DL v2.2 闭环自训练核心（TriMask-RVW / PGPLR / IterativeEngine）
│   ├── training_data/           # 训练数据清单 (datasets.json)
│   ├── weights/                 # [不入库] 模型权重，按架构分目录
│   ├── cache/                   # [不入库] patch 缓存
│   └── storage/                 # [不入库] 保存的预测结果
├── frontend/
│   ├── login.html               # 登录页
│   ├── index.html               # 预测主页面（4 步向导）
│   ├── training.html            # 训练页面（实验性）
│   ├── css/style.css            # 统一主题样式
│   └── js/                      # app.js / training.js
├── deployment/                  # Dockerfile、Cloud Build、部署文档
├── start.bat / stop.bat         # Windows 本地启停脚本
├── .github/                     # CI 工作流、PR / Issue 模板
└── .env.example 等规范文件
```

---

## 快速开始

### 1. 环境要求

- Python **3.10+**（推荐 3.10 / 3.12）
- 无需 GPU，CPU 即可推理
- 可访问 Google Earth Engine 的网络环境
- 现代浏览器（Chrome / Edge）

### 2. 安装依赖

```bash
python -m venv venv

# Windows
venv\Scripts\pip install -r backend\requirements.txt
# Linux / macOS
# source venv/bin/activate && pip install -r backend/requirements.txt
```

### 3. 准备配置与凭据（均不入库）

| 项目 | 放置路径 | 说明 |
|------|----------|------|
| 环境变量 | `backend/.env` | 由 `backend/.env.example` 复制后修改 |
| GEE 服务账户密钥 | `SERVICE_ACCOUNT_KEY/*.json` | `.env` 中 `SERVICE_ACCOUNT_KEY` 指向该文件 |
| 模型权重 | `backend/weights/unet/unet64_V3_round7.pth` | 默认权重；其他架构放 `weights/deeplabv3plus/` 等 |

必需的 GEE 侧权限（Google Cloud 控制台操作）：

1. 启用 Earth Engine API
2. 项目在 [Earth Engine 注册页](https://code.earthengine.google.com/register) 完成注册
3. 为服务账号授予 `roles/earthengine.writer`（建议再加 `roles/serviceusage.serviceUsageConsumer`）

`.env` 关键配置：

```dotenv
SERVICE_ACCOUNT_EMAIL=your-sa@your-project.iam.gserviceaccount.com
SERVICE_ACCOUNT_KEY=./SERVICE_ACCOUNT_KEY/your-key.json
APP_USERS=admin:ChangeMe123
SESSION_SECRET=change-me-to-a-long-random-string
```

完整配置项见下表。

### 4. 启动

**Windows 一键启动：**

```bat
start.bat
```

**或手动启动：**

```bash
cd backend
uvicorn main:app --host 127.0.0.1 --port 8000
```

访问 <http://127.0.0.1:8000>，会自动跳转到登录页，使用 `.env` 中 `APP_USERS` 配置的账号登录。

停止服务：`stop.bat` 或 `Ctrl+C`。

### 5. 体验预测流程

1. 登录后进入「水稻制图向导」
2. 第 1 步点击 **一键试用示例区域（美国加州 Richvale 水稻区）**，自动进入下一步
3. 第 2 步保持默认模型与年份（2025），点「下一步」
4. 第 3 步依次点击 ② 下载 64 波段数据 → ③ 开始预测（示例区域已预缓存时速度很快）
5. 第 4 步自动展开：查看统计、拖动阈值实时重分类、保存到历史记录

> 首次启动后首次加载模型需约 1 分钟（PyTorch 导入 + 权重加载），属正常现象。

---

## 配置项说明

| 环境变量 | 必填 | 默认值 | 说明 |
|----------|------|--------|------|
| `SERVICE_ACCOUNT_EMAIL` | 是 | - | GEE 服务账户邮箱 |
| `SERVICE_ACCOUNT_KEY` | 是 | - | 服务账户密钥 JSON 路径 |
| `APP_USERS` | 建议 | `admin:admin123` | 登录账号，格式 `user1:pass1,user2:pass2`；未配置会回退默认账号并告警 |
| `SESSION_SECRET` | 建议 | 每次启动随机生成 | 会话签名密钥；未固定时重启服务需重新登录 |
| `MODEL_PATH` | 否 | 权重目录自动发现 | 仅作权重缺失时的回退路径 |
| `HOST` / `PORT` | 否 | `0.0.0.0` / `8000` | 服务监听地址（脚本中默认 127.0.0.1） |
| `CORS_ORIGINS` | 否 | `*` | 允许跨域的前端来源，逗号分隔；生产环境请显式限制 |

---

## API 概览

所有接口除非注明，均需登录（Cookie 会话）；未登录返回 `401`。交互式文档：`/api/docs`（Swagger UI）。

| 分组 | 方法与路径 | 说明 |
|------|------------|------|
| 认证 | `POST /api/auth/login` | 登录（支持 remember 7 天） |
| | `POST /api/auth/logout` | 退出登录 |
| | `GET /api/auth/me` | 当前登录状态 |
| 健康 | `GET /api/health` | 健康检查（公开） |
| 模型 | `GET /api/models` | 可用架构与权重列表 |
| | `POST /api/models/select` | 切换当前权重 |
| 任务 | `POST /api/tasks/preview` | 创建影像预览任务（可选） |
| | `POST /api/tasks/download` | 创建 64 波段数据下载任务 |
| | `POST /api/tasks/predict` | 创建预测任务 |
| | `GET /api/tasks` / `GET /api/tasks/{id}` | 任务列表 / 任务详情（含进度与结果） |
| | `POST /api/tasks/{id}/cancel` / `DELETE /api/tasks/{id}` | 取消 / 删除任务 |
| 结果 | `POST /api/threshold-from-task` | 基于概率图按新阈值重分类 |
| | `POST /api/storage/save` | 保存分类结果为 GeoTIFF |
| | `GET /api/storage` | 当前用户历史记录列表 |
| | `GET /api/storage/{id}` / `GET /api/storage/{id}/download` | 回看 / 下载 GeoTIFF |
| | `PUT /api/storage/{id}/rename` / `DELETE /api/storage/{id}` | 重命名 / 删除 |
| 页面 | `GET /login` / `GET /` / `GET /training` | 登录页 / 预测页 / 训练页 |

> 旧版同步接口（`/api/predict`、`/api/fetch-imagery` 等）仍保留用于兼容历史脚本，新开发请使用 `/api/tasks/*` 任务接口。

---

## 模型说明与适用范围

- 默认权重 `unet64_V3_round7.pth` 基于 **美国加州萨克拉门托河谷水稻区** 数据训练
- 在该区域（如 Richvale / Colusa / Biggs）识别效果可靠（示例区域水稻占比约 78%）；**其他地区（如中国江汉平原等）预测结果仅作流程演示，不代表真实种植情况**
- 输出为逐像元概率，0.5 为默认阈值；高于阈值判定为水稻
- 嵌入数据源：`GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`，可选年份 2018–2025

---

## 部署

- **Docker**：见 [`deployment/Dockerfile`](deployment/Dockerfile) 与 [`.dockerignore`](.dockerignore)
- **Google Cloud Run / Cloud Build**：见 [`deployment/DEPLOYMENT.md`](deployment/DEPLOYMENT.md)（含服务账户、密钥、环境变量、前端静态资源挂载说明）

生产环境部署前请务必完成 [SECURITY.md](SECURITY.md) 中的上线检查清单。

---

## 安全与数据保护

- `.env`、GEE 密钥、模型权重、缓存、用户预测结果均已在 `.gitignore` 中排除，**严禁提交到仓库**
- 登录密码当前为 `.env` 中的配置值，生产环境请使用高强度密码并启用 HTTPS
- 发现安全问题请按 [SECURITY.md](SECURITY.md) 流程私下联系维护者，不要公开提交 Issue

---

## 已知限制与后续计划

- 历史记录目前只能回看与下载，暂不支持对历史结果重新调阈值（需归档概率图）
- 暂未限制 ROI 最大区块数量，超大区域下载/推理耗时较长
- 训练页面为实验性功能，依赖 `scikit-learn`，预测演示无需使用
- 开发过程记录与版本变化见 [CHANGELOG.md](CHANGELOG.md)

---

## 参与贡献

流程与规范见 [CONTRIBUTING.md](CONTRIBUTING.md)。提交前请确认 CI（语法检查 + 敏感文件检查）通过。

---

## License

专有软件，保留所有权利。详见 [LICENSE](LICENSE)。
