"""
推理模块 - 滑动窗口推理，支持NumPy数组输入，无需文件路径依赖
"""
import numpy as np
import torch
from tqdm import tqdm

from .config import InferenceConfig
from .unet import UNet


def load_model(model_path=None, device=None):
    """
    加载预训练UNet模型权重

    Args:
        model_path: 模型权重文件路径 (.pth)
        device: 推理设备 (cpu/cuda)

    Returns:
        model: 加载好权重的UNet模型 (eval模式)
    """
    if model_path is None:
        model_path = InferenceConfig.MODEL_PATH
    if device is None:
        device = InferenceConfig.DEVICE

    model = UNet(
        in_channels=InferenceConfig.IN_CHANNELS,
        num_classes=InferenceConfig.NUM_CLASSES
    ).to(device)

    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    return model


def run_inference(model, image_array, patch_size=None, stride=None, device=None):
    """
    对输入影像执行滑动窗口推理

    Args:
        model: 加载好的UNet模型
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
        device = InferenceConfig.DEVICE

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
    with torch.no_grad():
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
        model: 加载好的UNet模型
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
