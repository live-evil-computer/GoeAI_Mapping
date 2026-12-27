"""
模型推理模块包
轻量导入: config/registry 立即加载；torch 相关组件 (UNet/DeepLabV3+/推理函数)
在首次访问时才导入并完成架构注册，避免仅扫描权重列表时触发 PyTorch 初始化
"""
from .config import InferenceConfig
from .registry import (
    register_architecture, get_architecture_class,
    list_architectures, scan_architectures, resolve_weight_path
)

__all__ = [
    'InferenceConfig',
    'UNet', 'DoubleConv',
    'register_architecture', 'get_architecture_class',
    'list_architectures', 'scan_architectures', 'resolve_weight_path',
    'load_model', 'run_inference', 'run_inference_from_file',
]

_LAZY_NAMES = {
    'UNet', 'DoubleConv',
    'load_model', 'run_inference', 'run_inference_from_file',
}


def __getattr__(name):
    """按需加载 torch 相关组件 (PEP 562)"""
    if name not in _LAZY_NAMES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    # 导入 unet / deeplabv3plus 时自动向注册表注册架构
    from .unet import UNet, DoubleConv
    from . import deeplabv3plus  # noqa: F401  触发 DeepLabV3+ 注册
    from .inference import load_model, run_inference, run_inference_from_file

    globals().update({
        'UNet': UNet,
        'DoubleConv': DoubleConv,
        'load_model': load_model,
        'run_inference': run_inference,
        'run_inference_from_file': run_inference_from_file,
    })
    return globals()[name]
