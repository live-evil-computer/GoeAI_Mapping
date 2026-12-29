# ==================== GeoAI Rice Mapping - Dockerfile ====================
# 基于 Python 3.10，CPU 推理即可
# 构建: docker build -t geoai-rice-mapping -f deployment/Dockerfile .
# 运行: docker run -p 8000:8000 --env-file backend/.env \
#         -v $(pwd)/backend/weights:/app/backend/weights \
#         -v $(pwd)/SERVICE_ACCOUNT_KEY:/app/backend/keys geoai-rice-mapping

FROM python:3.10-slim

WORKDIR /app

# 安装系统依赖 (rasterio / GDAL)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gdal-bin \
    libgdal-dev \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

ENV GDAL_VERSION=3.6.4
ENV CPLUS_INCLUDE_PATH=/usr/include/gdal
ENV C_INCLUDE_PATH=/usr/include/gdal

# 安装 Python 依赖 (版本已锁定)
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# 复制后端与前端代码 (后端同时托管前端静态页面)
COPY backend/ ./backend/
COPY frontend/ ./frontend/

# 数据目录 (通过卷挂载持久化)
RUN mkdir -p /app/backend/weights /app/backend/cache /app/backend/storage /app/backend/training_data

# 以非 root 用户运行
RUN useradd -m -u 10001 appuser && chown -R appuser:appuser /app
USER appuser

WORKDIR /app/backend

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import requests; r = requests.get('http://localhost:8000/api/health', timeout=5); exit(0 if r.ok else 1)"

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
