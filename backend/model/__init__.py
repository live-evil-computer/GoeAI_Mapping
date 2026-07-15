"""
模型推理模块包
导出核心组件供后端服务使用
"""
from .config import InferenceConfig
from .unet import UNet, DoubleConv
from .registry import (
    register_architecture, get_architecture_class,
    list_architectures, scan_architectures, resolve_weight_path
)
from .inference import load_model, run_inference, run_inference_from_file

# 注册 DeepLabV3+ (导入即触发注册)
from . import deeplabv3plus

__all__ = [
    'InferenceConfig',
    'UNet',
    'DoubleConv',
    'register_architecture',
    'get_architecture_class',
    'list_architectures',
    'scan_architectures',
    'resolve_weight_path',
    'load_model',
    'run_inference',
    'run_inference_from_file',
]
