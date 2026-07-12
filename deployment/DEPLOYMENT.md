# GeoAI Rice Mapping - GCP部署方案

## 架构概览

```
用户浏览器 (前端)
    │
    ├── Leaflet.js 地图 (绘制ROI)
    │
    ▼ HTTPS
Google Cloud Run (FastAPI后端)
    ├── /api/fetch-imagery  → GEE API (获取Embedding)
    ├── /api/predict        → UNet推理 → Base64 PNG
    └── /api/health         → 健康检查
    │
    ▼
Google Earth Engine (Satellite Embedding V1)
```

## 前置准备

### 1. GCP项目与服务启用

```bash
# 设置项目ID
export PROJECT_ID="your-project-id"
gcloud config set project $PROJECT_ID

# 启用API
gcloud services enable \
    run.googleapis.com \
    cloudbuild.googleapis.com \
    containerregistry.googleapis.com \
    earthengine.googleapis.com \
    secretmanager.googleapis.com
```

### 2. GEE服务账户

```bash
# 创建服务账户
gcloud iam service-accounts create gee-service-account \
    --display-name="GEE Service Account"

# 授予Earth Engine权限
gcloud projects add-iam-policy-binding $PROJECT_ID \
    --member="service-account:gee-service-account@$PROJECT_ID.iam.gserviceaccount.com" \
    --role="roles/earthengine.user"

# 创建密钥
gcloud iam service-accounts keys create gee-key.json \
    --iam-account=gee-service-account@$PROJECT_ID.iam.gserviceaccount.com
```

### 3. 模型权重上传到GCS

```bash
# 创建存储桶
gsutil mb gs://your-bucket-name

# 上传模型权重
gsutil cp unet64_round7.pth gs://your-bucket-name/models/

# 设置权限 (让Cloud Run服务账户可读取)
gsutil acl ch -u gee-service-account@$PROJECT_ID.iam.gserviceaccount.com:R \
    gs://your-bucket-name/models/unet64_round7.pth
```

### 4. 创建Secret Manager密钥

```bash
# 存储服务账户邮箱
echo -n "gee-service-account@$PROJECT_ID.iam.gserviceaccount.com" | \
    gcloud secrets create gee-service-email --data-file=-

# 存储密钥文件路径 (容器内路径)
echo -n "/app/backend/keys/gee-key.json" | \
    gcloud secrets create gee-service-key-path --data-file=-
```

## 部署方式

### 方式一: Cloud Build自动部署 (推荐)

```bash
# 触发Cloud Build
gcloud builds submit --config deployment/cloudbuild.yaml .
```

### 方式二: 手动部署到Cloud Run

```bash
# 1. 构建并推送镜像
gcloud builds submit \
    --tag gcr.io/$PROJECT_ID/geoai-rice-mapping

# 2. 部署到Cloud Run
gcloud run deploy geoai-rice-mapping \
    --image gcr.io/$PROJECT_ID/geoai-rice-mapping \
    --region us-central1 \
    --platform managed \
    --port 8000 \
    --memory 4Gi \
    --cpu 2 \
    --timeout 300 \
    --allow-unauthenticated \
    --set-env-vars MODEL_PATH=/app/backend/weights/unet64_round7.pth \
    --set-secrets SERVICE_ACCOUNT_EMAIL=gee-service-email:latest \
    --set-secrets SERVICE_ACCOUNT_KEY=gee-service-key-path:latest
```

### 方式三: 本地Docker部署 (开发)

```bash
# 构建镜像
docker build -t geoai-rice-mapping -f deployment/Dockerfile .

# 创建.env文件
cp backend/.env.example backend/.env
# 编辑.env填入实际值

# 运行容器
docker run -p 8000:8000 --env-file backend/.env \
    -v $(pwd)/backend/weights:/app/backend/weights \
    -v $(pwd)/backend/keys:/app/backend/keys \
    geoai-rice-mapping
```

## 前端部署

前端为纯静态文件，可部署到:

### Firebase Hosting
```bash
npm install -g firebase-tools
firebase init hosting
# 选择 frontend/ 目录
firebase deploy
```

### Google Cloud Storage + CDN
```bash
gsutil mb gs://your-frontend-bucket
gsutil -m cp -r frontend/* gs://your-frontend-bucket/
gsutil web set -m index.html gs://your-frontend-bucket
```

### Cloud Run (与后端一起)
FastAPI已配置静态文件服务，前端与后端可部署在同一Cloud Run实例。

## GPU支持 (可选)

如需GPU加速推理:

```bash
# 使用NVIDIA GPU镜像
gcloud run deploy geoai-rice-mapping \
    --image gcr.io/$PROJECT_ID/geoai-rice-mapping \
    --region us-central1 \
    --platform managed \
    --gpu 1 \
    --gpu-type nvidia-l4 \
    --memory 8Gi \
    --cpu 4 \
    --timeout 300
```

注意: GPU Cloud Run目前为预览版，需在特定区域部署。

## 环境变量说明

| 变量名 | 说明 | 示例值 |
|--------|------|--------|
| MODEL_PATH | 模型权重路径 | /app/backend/weights/unet64_round7.pth |
| SERVICE_ACCOUNT_EMAIL | GEE服务账户邮箱 | sa@project.iam.gserviceaccount.com |
| SERVICE_ACCOUNT_KEY | GEE密钥文件路径 | /app/backend/keys/gee-key.json |
| HOST | 服务器地址 | 0.0.0.0 |
| PORT | 服务器端口 | 8000 |

## 监控与日志

```bash
# 查看Cloud Run日志
gcloud run services logs read geoai-rice-mapping --region us-central1

# 查看服务状态
gcloud run services describe geoai-rice-mapping --region us-central1
```

## 成本估算

| 服务 | 免费额度 | 预估成本 |
|------|---------|---------|
| Cloud Run | 200万请求/月 | 低 (按使用计费) |
| GEE | 非商业用途免费 | 免费 |
| Cloud Storage | 5GB | ~$0.02/GB/月 |
| Container Registry | 0.5GB | ~$0.01/GB/月 |
| Secret Manager | 6个密钥 | 免费 |
