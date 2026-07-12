"""
推理配置模块 - 仅包含推理相关配置，排除所有训练参数
"""
import os
import torch


class InferenceConfig:
    """UNet推理配置 - 自包含，无需训练代码依赖"""

    # --- 模型架构 ---
    IN_CHANNELS = 64
    NUM_CLASSES = 2

    # --- 设备 ---
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --- 推理参数 ---
    PATCH_SIZE = 512
    STRIDE = 256
    PROBABILITY_THRESHOLD = 0.5

    # --- 模型权重路径 ---
    # 优先使用环境变量，便于容器化部署
    MODEL_PATH = os.environ.get(
        'MODEL_PATH',
        os.path.join(os.path.dirname(__file__), '..', 'weights', 'unet64_round7.pth')
    )

    # --- GEE 配置 ---
    EMBEDDING_COLLECTION = 'GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL'
    EMBEDDING_SCALE = 30  # 米/像元
    EMBEDDING_BANDS = 64  # 嵌入维度

    # --- 输出可视化 ---
    # 概率值到颜色的映射 (R, G, B, A)
    COLORMAP_LOW = (0, 0, 0, 0)        # 低概率: 透明
    COLORMAP_HIGH = (46, 125, 50, 200)  # 高概率: 绿色 (水稻)
