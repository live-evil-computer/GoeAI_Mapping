# 部署指南 (Deployment Guide)

## 架构概览

```
用户浏览器
    │ HTTPS + 登录 Cookie
    ▼
FastAPI 服务 (本地 / Docker / Google Cloud Run)
    ├── 静态前端 (frontend/)          → 登录页 / 预测向导 / 训练页
    ├── /api/auth/*                   → 登录认证 (HttpOnly Cookie)
    ├── /api/tasks/*                  → 异步任务 (预览/下载/预测)
    ├── /api/threshold-from-task      → 阈值重分类
    ├── /api/storage/*                → 历史记录 / GeoTIFF 下载
    └── /api/health                   → 健康检查 (公开)
    │
    ▼
Google Earth Engine (Satellite Embedding V1)
```

> 后端同时托管前端静态文件，单体部署即可对外提供服务。

---

## 前置准备 (GCP)

### 1. 启用 API

```bash
export PROJECT_ID="your-project-id"
gcloud config set project $PROJECT_ID

gcloud services enable \
    run.googleapis.com \
    cloudbuild.googleapis.com \
    containerregistry.googleapis.com \
    earthengine.googleapis.com \
    secretmanager.googleapis.com
```

### 2. 注册 Earth Engine 并创建服务账户

1. 在 <https://code.earthengine.google.com/register> 为项目完成 Earth Engine 注册（非商业用途免费）
2. 创建服务账户并授予最小权限：

```bash
gcloud iam service-accounts create gee-service-account \
    --display-name="GEE Service Account"

gcloud projects add-iam-policy-binding $PROJECT_ID \
    --member="serviceAccount:gee-service-account@$PROJECT_ID.iam.gserviceaccount.com" \
    --role="roles/earthengine.writer"

gcloud projects add-iam-policy-binding $PROJECT_ID \
    --member="serviceAccount:gee-service-account@$PROJECT_ID.iam.gserviceaccount.com" \
    --role="roles/serviceusage.serviceUsageConsumer"

gcloud iam service-accounts keys create gee-key.json \
    --iam-account=gee-service-account@$PROJECT_ID.iam.gserviceaccount.com
```

> 若服务账户调用 Earth Engine 返回 `403 earthengine.computations.create denied`，请检查上述 IAM 角色与项目注册状态。

### 3. 模型权重

模型权重不随仓库分发。Cloud Run 部署推荐使用 GCS 卷挂载或启动时下载：

```bash
gsutil mb gs://your-bucket-name
gsutil cp unet64_V3_round7.pth gs://your-bucket-name/models/unet64_V3_round7.pth
```

### 4. 创建 Secret Manager 密钥

```bash
# GEE 服务账户邮箱
echo -n "gee-service-account@$PROJECT_ID.iam.gserviceaccount.com" | \
    gcloud secrets create gee-service-email --data-file=-

# 容器内密钥文件路径 (密钥 JSON 通过挂载或镜像构建注入)
echo -n "/app/backend/keys/gee-key.json" | \
    gcloud secrets create gee-service-key-path --data-file=-

# 登录账号 (格式 user1:pass1,user2:pass2，生产环境请使用强密码)
echo -n "admin:PleaseChangeMe!" | \
    gcloud secrets create app-users --data-file=-

# 会话签名密钥 (随机长字符串)
openssl rand -hex 32 | tr -d '\n' | \
    gcloud secrets create session-secret --data-file=-

# 授权 Cloud Run 运行时服务账户读取以上密钥
for s in gee-service-email gee-service-key-path app-users session-secret; do
    gcloud secrets add-iam-policy-binding $s \
        --member="serviceAccount:YOUR_RUNTIME_SA@$PROJECT_ID.iam.gserviceaccount.com" \
        --role="roles/secretmanager.secretAccessor"
done
```

---

## 部署方式

### 方式一：Cloud Build 自动部署（推荐）

```bash
gcloud builds submit --config deployment/cloudbuild.yaml .
```

### 方式二：手动部署到 Cloud Run

```bash
# 1. 构建并推送镜像
gcloud builds submit --tag gcr.io/$PROJECT_ID/geoai-rice-mapping

# 2. 部署
gcloud run deploy geoai-rice-mapping \
    --image gcr.io/$PROJECT_ID/geoai-rice-mapping \
    --region us-central1 \
    --platform managed \
    --port 8000 \
    --memory 4Gi \
    --cpu 2 \
    --timeout 300 \
    --set-env-vars MODEL_PATH=/app/backend/weights/unet/unet64_V3_round7.pth \
    --set-env-vars CORS_ORIGINS=https://your-domain.example.com \
    --set-secrets SERVICE_ACCOUNT_EMAIL=gee-service-email:latest \
    --set-secrets SERVICE_ACCOUNT_KEY=gee-service-key-path:latest \
    --set-secrets APP_USERS=app-users:latest \
    --set-secrets SESSION_SECRET=session-secret:latest
```

> Cloud Run 容器内 `backend/weights`、`backend/cache`、`backend/storage` 为容器本地磁盘，实例重启后会丢失；如需持久化，请挂载 Cloud Storage FUSE 或外部存储。

### 方式三：本地 Docker

```bash
# 准备 .env
cp backend/.env.example backend/.env
# 编辑 backend/.env 填入实际配置

docker build -t geoai-rice-mapping -f deployment/Dockerfile .

docker run -p 8000:8000 --env-file backend/.env \
    -v $(pwd)/backend/weights:/app/backend/weights \
    -v $(pwd)/SERVICE_ACCOUNT_KEY:/app/backend/keys \
    geoai-rice-mapping
```

> `backend/.env` 中 `SERVICE_ACCOUNT_KEY` 路径应改为容器内路径，例如 `/app/backend/keys/your-key.json`。

### 方式四：Windows 本地运行（演示/开发）

见根目录 [README.md](../README.md) 的「快速开始」。`start.bat` / `stop.bat` 均已使用相对路径，可随仓库迁移到其他 Windows 机器。

---

## 环境变量说明

| 变量名 | 必填 | 说明 | 示例 |
|--------|------|------|------|
| `SERVICE_ACCOUNT_EMAIL` | 是 | GEE 服务账户邮箱 | `sa@project.iam.gserviceaccount.com` |
| `SERVICE_ACCOUNT_KEY` | 是 | 服务账户密钥 JSON 路径 | `/app/backend/keys/gee-key.json` |
| `APP_USERS` | 建议 | 登录账号列表 `user1:pass1,user2:pass2` | `admin:StrongPass#2026` |
| `SESSION_SECRET` | 建议 | 会话签名密钥（随机长字符串） | `openssl rand -hex 32` 生成 |
| `MODEL_PATH` | 否 | 权重回退路径（默认自动扫描 `weights/{arch}/`） | `/app/backend/weights/unet/unet64_V3_round7.pth` |
| `CORS_ORIGINS` | 否 | 允许跨域的前端来源，逗号分隔；默认 `*` | `https://your-domain.example.com` |
| `HOST` / `PORT` | 否 | 监听地址/端口 | `0.0.0.0` / `8000` |

---

## 上线前检查

请逐项确认 [SECURITY.md](../SECURITY.md) 中的「生产环境上线检查清单」，重点包括：

- 更换默认账号密码、配置固定 `SESSION_SECRET`
- 限制 `CORS_ORIGINS`
- 前置 HTTPS（Cloud Run 默认提供 HTTPS；自建服务器请配置反向代理）
- 保护或关闭 `/api/docs`、`/api/openapi.json`
- 为持久化目录配置备份

---

## 监控与日志

```bash
# Cloud Run 日志
gcloud run services logs read geoai-rice-mapping --region us-central1

# 服务状态
gcloud run services describe geoai-rice-mapping --region us-central1

# 健康检查
curl https://<cloud-run-url>/api/health
```

---

## 成本提示

| 服务 | 说明 |
|------|------|
| Cloud Run | 按请求与 CPU 使用计费；推理在 CPU 上执行，建议 2 vCPU / 4 GiB |
| Earth Engine | 非商业用途免费，需遵守 EE 使用条款 |
| Cloud Storage | 存放模型权重与（可选）持久化数据 |
| Secret Manager | 少量密钥基本在免费额度内 |
