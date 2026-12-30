"""
推理模块 (APD-DL v2.2 升级版)
- 滑动窗口推理 (256×256, stride=128 重叠平均)
- 自动波段级 NaN/Inf 中位数清洗 (sanitize_image)
- 同时兼容旧版双通道权重 (p 空间 sigmoid) 与 APD-DL v2.2 单通道权重 (q 空间 untilt 校准)
"""
import math
import os
import numpy as np
import torch
from tqdm import tqdm

from .config import InferenceConfig
from .registry import get_architecture_class, resolve_weight_path


def _sanitize_raster(img: np.ndarray) -> np.ndarray:
    """波段级非有限值清洗: 将 NaN/Inf 替换为该波段有限像素中位数 (全无效则填 0.0)"""
    arr = np.asarray(img, dtype=np.float32)
    if np.isfinite(arr).all():
        return arr
    out = arr.copy()
    if out.ndim == 3:
        for c in range(out.shape[0]):
            band = out[c]
            finite = np.isfinite(band)
            if not finite.all():
                band[~finite] = float(np.median(band[finite])) if finite.any() else 0.0
        return out
    finite = np.isfinite(out)
    out[~finite] = float(np.median(out[finite])) if finite.any() else 0.0
    return out


def _is_v22_unet_state_dict(state_dict: dict) -> bool:
    """检测 state_dict 是否来自 APD-DL v2.2 UNetV22 (`enc1.block.*` / `head.*`)"""
    return any(k.startswith("enc1.block.") or k.startswith("head.") for k in state_dict.keys())


def load_model(arch_name: str = None, weight_name: str = None, device=None):
    """
    动态加载模型 (兼容旧版 OrderedDict 权重与 APD-DL v2.2 元数据权重)

    Returns:
        model: 加载好权重的 PyTorch 模型 (eval 模式, 附带 `model._apd_meta`)
    """
    if arch_name is None:
        arch_name = InferenceConfig.DEFAULT_ARCH
    if weight_name is None:
        weight_name = InferenceConfig.DEFAULT_WEIGHT
    if device is None:
        device = InferenceConfig.get_device()

    model_class = get_architecture_class(arch_name)
    if model_class is None:
        raise ValueError(f"Unknown architecture: '{arch_name}'")

    weight_path = resolve_weight_path(arch_name, weight_name)
    if weight_path is None:
        weight_path = InferenceConfig.MODEL_PATH
        if not os.path.exists(weight_path):
            raise FileNotFoundError(
                f"Weight not found: tried '{arch_name}/{weight_name}' via registry "
                f"and fallback '{weight_path}'"
            )

    raw_ckpt = torch.load(weight_path, map_location=device, weights_only=False)

    if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt:
        state_dict = raw_ckpt["state_dict"]
        params = dict(raw_ckpt.get("params") or {})
        in_ch = int(params.get("in_channels", InferenceConfig.IN_CHANNELS))
        base_ch = int(params.get("base_channels", 64))
        out_ch = int(params.get("out_channels", params.get("num_classes", 1)))
        cw = raw_ckpt.get("class_weights")
        prob_space = str(raw_ckpt.get("prob_space", "q" if cw else "p"))
        rec_thr = float(raw_ckpt.get("final_threshold", InferenceConfig.PROBABILITY_THRESHOLD))
    else:
        state_dict = raw_ckpt
        in_ch = InferenceConfig.IN_CHANNELS
        base_ch = 64
        out_ch = InferenceConfig.NUM_CLASSES
        cw = None
        prob_space = "p"
        rec_thr = InferenceConfig.PROBABILITY_THRESHOLD

    if arch_name == "unet" and _is_v22_unet_state_dict(state_dict):
        from .unet import UNetV22

        if "head.weight" in state_dict:
            out_ch = int(state_dict["head.weight"].shape[0])
        if "enc1.block.0.weight" in state_dict:
            base_ch = int(state_dict["enc1.block.0.weight"].shape[0])
            in_ch = int(state_dict["enc1.block.0.weight"].shape[1])
        model = UNetV22(in_channels=in_ch, base_channels=base_ch, out_channels=out_ch).to(device)
    else:
        if "decoder.last_conv.8.weight" in state_dict:
            out_ch = int(state_dict["decoder.last_conv.8.weight"].shape[0])
        model = model_class(in_channels=in_ch, num_classes=out_ch).to(device)

    model.load_state_dict(state_dict)
    model.eval()
    model._apd_meta = {
        "prob_space": prob_space,
        "class_weights": tuple(cw) if (cw and len(cw) == 2) else None,
        "recommended_threshold": rec_thr,
        "out_channels": out_ch,
        "in_channels": in_ch,
    }
    return model


def run_inference(model, image_array, patch_size=None, stride=None, device=None, prob_space=None):
    """
    对输入 SE-V1 影像执行带 NaN 清洗与 q/p 空间自动校准的滑动窗口推理

    Args:
        model: 加载好的模型
        image_array: numpy数组, shape=(C, H, W), float32 (SE-V1 C=64)
        patch_size: 滑动窗口大小 (默认256)
        stride: 滑动步长 (默认128)
        device: 推理设备
        prob_space: 可选覆盖 'q' 或 'p' (默认按权重元数据自动选择)

    Returns:
        prob_map: numpy数组, shape=(H, W), 值域[0,1], 水稻概率
    """
    if patch_size is None:
        patch_size = InferenceConfig.PATCH_SIZE
    if stride is None:
        stride = InferenceConfig.STRIDE
    if device is None:
        device = InferenceConfig.get_device()

    image_array = _sanitize_raster(image_array)
    c, h, w = image_array.shape
    orig_h, orig_w = h, w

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

    def _calc_starts(size, p_size, s):
        if size <= p_size:
            return [0]
        starts = list(range(0, size - p_size + 1, s))
        if starts[-1] != size - p_size:
            starts.append(size - p_size)
        return starts

    row_starts = _calc_starts(h, patch_size, stride)
    col_starts = _calc_starts(w, patch_size, stride)

    meta = getattr(model, "_apd_meta", {}) or {}
    use_space = prob_space or meta.get("prob_space", "p")
    cw = meta.get("class_weights")
    logit_shift = 0.0
    if use_space == "q" and cw is not None:
        w_r, w_n = float(cw[0]), float(cw[1])
        if w_r > 0 and w_n > 0:
            logit_shift = math.log(max(w_r, 1e-12) / max(w_n, 1e-12))

    model.eval()
    with torch.inference_mode():
        for r in tqdm(row_starts, desc="Inference", leave=False):
            for col in col_starts:
                img_patch = image_array[:, r:r + patch_size, col:col + patch_size]
                tensor = torch.from_numpy(img_patch).unsqueeze(0).to(device)

                out = model(tensor)
                z = out[:, 0, :, :] if out.shape[1] == 1 else out[:, 1, :, :]
                pred = torch.sigmoid(z.float() - logit_shift)
                pred_np = pred.cpu().numpy().squeeze()

                prob_map[r:r + patch_size, col:col + patch_size] += pred_np
                count_map[r:r + patch_size, col:col + patch_size] += 1

    count_map[count_map == 0] = 1
    prob_map = prob_map / count_map
    prob_map = prob_map[:orig_h, :orig_w]

    return prob_map


def run_inference_from_file(model, tif_path, output_path=None):
    """从 GeoTIFF 文件读取影像并执行推理"""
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
