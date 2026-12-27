"""
推理模块 - 滑动窗口推理，支持NumPy数组输入，无需文件路径依赖
"""
import os
import numpy as np
import torch
from tqdm import tqdm

from .config import InferenceConfig
from .registry import get_architecture_class, resolve_weight_path


def load_model(arch_name: str = None, weight_name: str = None, device=None):
    """
    动态加载模型 (通过注册表 + 权重目录扫描)

    Args:
        arch_name: 架构名称 (如 'unet')，默认 InferenceConfig.DEFAULT_ARCH
        weight_name: 权重文件名 (如 'unet64_V3_round7.pth')，默认 InferenceConfig.DEFAULT_WEIGHT
        device: 推理设备 (cpu/cuda)

    Returns:
        model: 加载好权重的模型 (eval模式)
    """
    if arch_name is None:
        arch_name = InferenceConfig.DEFAULT_ARCH
    if weight_name is None:
        weight_name = InferenceConfig.DEFAULT_WEIGHT
    if device is None:
        device = InferenceConfig.get_device()

    # 获取架构类
    model_class = get_architecture_class(arch_name)
    if model_class is None:
        raise ValueError(f"Unknown architecture: '{arch_name}'. Available: {get_architecture_class.__dict__.get('_registry', {}).keys()}")

    # 解析权重路径
    weight_path = resolve_weight_path(arch_name, weight_name)
    if weight_path is None:
        # 回退到旧版 MODEL_PATH
        weight_path = InferenceConfig.MODEL_PATH
        if not os.path.exists(weight_path):
            raise FileNotFoundError(
                f"Weight not found: tried '{arch_name}/{weight_name}' via registry "
                f"and fallback '{weight_path}'"
            )

    # 创建模型实例
    model = model_class(
        in_channels=InferenceConfig.IN_CHANNELS,
        num_classes=InferenceConfig.NUM_CLASSES
    ).to(device)

    # 加载权重
    state_dict = torch.load(weight_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    return model


def run_inference(model, image_array, patch_size=None, stride=None, device=None):
    """
    对输入影像执行滑动窗口推理

    Args:
        model: 加载好的模型
        image_array: numpy数组, shape=(C, H, W), float32
        patch_size: 滑动窗口大小 (默认256)
        stride: 滑动步长 (默认128)
        device: 推理设备

    Returns:
        prob_map: numpy数组, shape=(H, W), 值域[0,1], 水稻概率
    """
    if patch_size is None:
        patch_size = InferenceConfig.PATCH_SIZE
    if stride is None:
        stride = InferenceConfig.STRIDE
    if device is None:
        device = InferenceConfig.get_device()

    c, h, w = image_array.shape
    orig_h, orig_w = h, w  # 记录原始尺寸，用于最终裁剪

    # 处理影像小于patch_size的情况
    if h < patch_size or w < patch_size:
        pad_h = max(0, patch_size - h)
        pad_w = max(0, patch_size - w)
        image_array = np.pad(
            image_array,
            ((0, 0), (0, pad_h), (0, pad_w)),
            mode='reflect'
        )
        c, h, w = image_array.shape

    prob_map = np.zeros((h, w), dtype=np.float32)
    count_map = np.zeros((h, w), dtype=np.uint16)

    # 计算滑动窗口起始位置，确保覆盖到右下边缘
    def _calc_starts(size, p_size, s):
        if size <= p_size:
            return [0]
        starts = list(range(0, size - p_size + 1, s))
        if starts[-1] != size - p_size:
            starts.append(size - p_size)
        return starts

    row_starts = _calc_starts(h, patch_size, stride)
    col_starts = _calc_starts(w, patch_size, stride)

    model.eval()
    with torch.inference_mode():
        for r in tqdm(row_starts, desc="Inference", leave=False):
            for col in col_starts:
                img_patch = image_array[:, r:r + patch_size, col:col + patch_size]
                tensor = torch.from_numpy(img_patch).unsqueeze(0).to(device)

                # 模型用 BCEWithLogitsLoss 训练，输出 logit，需用 sigmoid 转概率
                pred = torch.sigmoid(model(tensor)[:, 1, :, :])
                pred_np = pred.cpu().numpy().squeeze()

                prob_map[r:r + patch_size, col:col + patch_size] += pred_np
                count_map[r:r + patch_size, col:col + patch_size] += 1

    # 处理重叠区域: 取平均
    count_map[count_map == 0] = 1
    prob_map = prob_map / count_map

    # 裁剪到原始尺寸 (去除padding，保证与输入影像和边界精确对齐)
    prob_map = prob_map[:orig_h, :orig_w]

    return prob_map


def run_inference_from_file(model, tif_path, output_path=None):
    """
    从GeoTIFF文件读取影像并执行推理 (兼容原始接口)

    Args:
        model: 加载好的模型
        tif_path: 输入GeoTIFF文件路径
        output_path: 输出概率图保存路径 (可选)

    Returns:
        prob_map: numpy数组, shape=(H, W), 水稻概率
    """
    import rasterio

    with rasterio.open(tif_path) as src:
        image = src.read().astype(np.float32)
        profile = src.profile.copy()

    prob_map = run_inference(model, image)

    if output_path:
        profile.update(dtype=rasterio.float32, count=1, compress='lzw')
        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(prob_map.astype(np.float32), 1)

    return prob_map
