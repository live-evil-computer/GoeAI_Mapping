# ==================== GeoAI Rice Mapping - Dockerfile ====================
# 基于Python 3.10, 支持CPU/GPU推理
# 构建命令: docker build -t geoai-rice-mapping .
# 运行命令: docker run -p 8000:8000 --env-file .env geoai-rice-mapping

FROM python:3.10-slim

# 设置工作目录
WORKDIR /app

# 安装系统依赖 (rasterio需要GDAL)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gdal-bin \
    libgdal-dev \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# 设置GDAL环境变量
ENV GDAL_VERSION=3.6.4
ENV CPLUS_INCLUDE_PATH=/usr/include/gdal
ENV C_INCLUDE_PATH=/usr/include/gdal

# 安装Python依赖
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# 复制后端代码
COPY backend/ ./backend/
WORKDIR /app/backend

# 创建模型权重目录
RUN mkdir -p weights

# 暴露端口
EXPOSE 8000

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/api/health')" || exit 1

# 启动命令
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
