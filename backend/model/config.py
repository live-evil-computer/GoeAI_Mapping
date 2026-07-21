"""
推理配置模块 - 仅包含推理相关配置，排除所有训练参数
注意: 本模块使用懒加载引入 torch，避免模块导入时触发 PyTorch 初始化
"""
import os


class InferenceConfig:
    """UNet推理配置 - 自包含，无需训练代码依赖"""

    # --- 模型架构 ---
    IN_CHANNELS = 64
    NUM_CLASSES = 2

    # --- 设备 (懒加载) ---
    @classmethod
    def get_device(cls):
        if cls._device is None:
            import torch
            cls._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return cls._device
    _device = None

    # --- 推理参数 (匹配训练时的256x256) ---
    PATCH_SIZE = 256
    STRIDE = 128
    PROBABILITY_THRESHOLD = 0.5

    # --- 模型选择 (v3.0: 架构 + 权重文件名) ---
    DEFAULT_ARCH = os.environ.get('MODEL_ARCH', 'unet')
    DEFAULT_WEIGHT = os.environ.get('MODEL_WEIGHT', 'unet64_V3_round7.pth')

    # --- 模型权重路径 (旧版兼容) ---
    MODEL_PATH = os.environ.get(
        'MODEL_PATH',
        os.path.join(os.path.dirname(__file__), '..', 'weights', 'unet', 'unet64_V3_round7.pth')
    )

    # --- GEE 配置 ---
    EMBEDDING_COLLECTION = 'GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL'
    EMBEDDING_SCALE = 30  # 米/像元
    EMBEDDING_BANDS = 64  # 嵌入维度
    BAND_NAMES = [f'A{i:02d}' for i in range(64)]  # A00-A63

    # --- 缓存配置 ---
    # Patch网格: 256×256像素, 30m, EPSG:4326
    PATCH_PIXELS = 256  # 每个patch的像素数
    # 30m转换为度 (赤道附近近似)
    PATCH_PIXEL_DEG = 30.0 / 111320.0  # ≈0.0002695°
    # 单个patch的度数跨度
    PATCH_DEG = PATCH_PIXELS * PATCH_PIXEL_DEG  # ≈0.069° ≈7.68km
    # 缓存目录
    CACHE_DIR = os.environ.get(
        'CACHE_DIR',
        os.path.join(os.path.dirname(__file__), '..', 'cache')
    )
    CACHE_DB = os.path.join(CACHE_DIR, 'metadata.db') if CACHE_DIR else None
    PATCH_DIR = os.path.join(CACHE_DIR, 'patches') if CACHE_DIR else None

    # --- 输出可视化 ---
    COLORMAP_LOW = (0, 0, 0, 0)        # 低概率: 透明
    COLORMAP_HIGH = (46, 125, 50, 200)  # 高概率: 绿色 (水稻)
