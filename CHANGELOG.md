# 更新日志 (Changelog)

本项目遵循语义化版本思路，按发布节点记录主要变更。最新版本在最上方。

## V3.0 (2026-12-30)

### 升级 (APD-DL v2.2 · SE-V1)
- 训练核心全面升级至 **APD-DL v2.2** 架构，模态保持 **Satellite Embedding V1 (SE-V1, 64波段)**
- **TriMask-RVW 先验决策树对齐论文 3.1.1**：统一 GEE 端与本地 NumPy 端实现（`0.235 < x < 0.346`, `y < 0.50`, 仅对 `y_lower` 做 5% 收紧 / 10% 放宽，双约束 `NDVI ∈ (0.05, 0.40)`、`NDWI ∈ (-0.30, -0.10)`）
- **PGPLR 候选池 Top-k% 节流与严格分位池隔离**：默认 `pool_mode="candidate_topk"` + `quantile_pool="train"`，彻底解决分位倒挂与测试集分布泄漏；保留修复自动解锁的 `global_lock` 模式及末 K 轮时序稳定性门控（`TemporalAccumulator`）
- **统一校准 $q$ 空间闭环与 Cosine LR**：WBCE 平方根比例权重 + logit 空间精确反解 $z_q = z - \ln(w_R / w_N)$ + 轮内余弦退火学习率 + 无监督 Li 最小交叉熵阈值
- **数据清洗与双向推理兼容**：新增波段级有限中位数清洗 `sanitize_image` 及统一 `PatchStore`（同时支持 `.npz` 与 Web GeoTIFF 数据集）；滑动窗口推理自动识别旧版双通道权重（`unet64_V3_round7.pth`）与新版 APD-DL v2.2 单通道校准权重
- 新增 SE-V1 标准配置（`backend/configs/`）、CLI 脚本（`backend/scripts/`）及无 GPU / 无深度学习执行的纯逻辑测试套件（`backend/tests/test_apd_dl_sev1.py`）

## V2.6 (2026-12-28)

### 新增
- 深空科技视觉主题：深色毛玻璃面板、渐变高亮、统一线描 SVG 图标、任务进度流光与交互动效
- 4 步引导式制图向导：选区域 → 设参数 → 跑预测 → 看结果，带步骤进度条、状态标签与自动推进
- 「制图流程 / 历史记录」页签切换与历史数量角标
- 一键试用示例区域（美国加州 Richvale 水稻区，2025 年数据已缓存）

### 变更
- 示例区域由江汉平原调整为加州 Richvale（训练分布内，演示识别率约 78%）
- 阈值滑块移至结果阶段；任务进度归入预测步骤；登录页同步新主题
- 选区逻辑统一为 `applyROIGeometry()`，绘图 / 上传 / 示例区域共用

## V2.5-login (2026-12-27)

### 新增
- 登录认证：`/api/auth/login`、`/api/auth/logout`、`/api/auth/me`
- `HttpOnly + SameSite=Lax` Cookie 会话，支持“记住登录状态 7 天”
- 全站接口登录保护（`/api/health`、认证接口、接口文档除外）
- 任务与历史预测记录按用户隔离

### 变更
- 新增 `APP_USERS`、`SESSION_SECRET` 环境变量
- 未登录访问页面自动跳转至 `/login`

## V2.4.e (2026-12-27)

### 修复
- 修复 patch 下载失败时向缓存写入全零数据并永久污染的问题；失败不再写缓存，可重试补下载
- 模型列表不再导入 PyTorch，首次 `/api/models` 由约 84s 降至 <1s

### 性能
- 缺失 patch 下载改为并发（3 并发）+ 主线程顺序落库，避免 SQLite 写锁冲突
- 推理使用 `torch.inference_mode()`

## V2.4.d (2026-12-27)

### 优化
- 耗时接口由 `async def` 改为同步 `def`，由 FastAPI 线程池执行，避免阻塞事件循环
- `.env` 按 `backend/.env` 绝对路径加载，支持任意目录启动
- 补充 `scikit-learn` 依赖说明；`.gitignore` 增加运行产物忽略

## V2.4.c (2026-12-25)

### 新增
- 异步任务队列与取消功能、任务级超时、结果自动清理
- 前端三步流程（预览 → 下载 → 预测）与图层管理优化

## V2.3 (2026-12-24)

### 新增
- AP-UDL 多轮自训练引擎：训练后基于置信度更新伪标签并迭代训练
- 训练评估指标（P/R/F1/IoA/OA）

## V2.2 (2026-12-22)

### 新增
- 训练模式数据准备管线：多源光学影像合成 + TriMask-RVW 伪标签生成 + patch 下载

## V2.1 (2026-12-18)

### 新增
- 动态模型选择与权重注册表（自动扫描 `backend/weights/{arch}/*.pth`）
- 支持 DeepLabV3+ 架构

## V2.0 (2026-12-15)

### 新增
- 任务队列、三步预测流程、本地 patch 缓存（SQLite + GeoTIFF）
- 阈值实时重分类接口 `/api/threshold-from-task`
- 预测结果持久化与 GeoTIFF 下载

## V1.0 (2026-12-08)

### 新增
- 首个可用版本：GEE Satellite Embedding 下载 + UNet 推理 + Leaflet 地图展示
