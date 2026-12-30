"""
模型架构注册表 — 动态发现架构和权重

注册规则:
  1. 模型类通过 @register_architecture("arch_name") 装饰器注册
  2. 注册名必须与 weights/ 下的子目录名一致
  3. 权重文件通过扫描 weights/{arch}/*.pth 自动发现

用法:
  from model.registry import list_architectures, create_model
  for arch in list_architectures():
      print(arch.name, arch.weights)
  model = create_model("unet", weight_path)
"""
import os
import logging
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ==================== 架构注册表 ====================
_registry: Dict[str, type] = {}


def register_architecture(name: str):
    """装饰器: 注册模型架构到注册表"""
    def decorator(cls):
        _registry[name] = cls
        logger.debug(f"Registered architecture: {name} -> {cls.__name__}")
        return cls
    return decorator


def get_architecture_class(name: str) -> Optional[type]:
    """获取架构类"""
    return _registry.get(name)


def list_architectures() -> List[str]:
    """列出所有已注册的架构名称"""
    return list(_registry.keys())


# ==================== 权重发现 ====================

def _get_weights_dir() -> str:
    """获取 weights 目录的绝对路径"""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'weights')


def scan_architectures() -> List[Dict]:
    """
    扫描 weights/ 目录，返回架构及其权重列表。
    只返回在注册表中有对应且文件夹存在 .pth 文件的架构。
    """
    weights_dir = _get_weights_dir()
    if not os.path.exists(weights_dir):
        logger.warning(f"Weights directory not found: {weights_dir}")
        return []

    result = []
    for entry in os.listdir(weights_dir):
        arch_dir = os.path.join(weights_dir, entry)
        if not os.path.isdir(arch_dir):
            continue

        arch_name = entry

        # 收集该架构下所有 .pth / .pt 文件
        weights = []
        for f in sorted(os.listdir(arch_dir)):
            if f.endswith('.pth') or f.endswith('.pt'):
                fpath = os.path.join(arch_dir, f)
                size_mb = round(os.path.getsize(fpath) / (1024 * 1024), 1)
                weights.append({
                    'filename': f,
                    'size_mb': size_mb,
                })

        result.append({
            'name': arch_name,
            'weights': weights,
        })

    return result


def resolve_weight_path(arch: str, weight: str) -> Optional[str]:
    """根据架构和权重文件名解析完整路径"""
    weights_dir = _get_weights_dir()
    path = os.path.join(weights_dir, arch, weight)
    if os.path.exists(path):
        return path
    return None
