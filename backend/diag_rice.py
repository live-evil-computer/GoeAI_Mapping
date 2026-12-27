"""
从多个已知水稻区域下载patch并测试模型。
若模型在某些区域能检测到水稻, 说明模型正常, 问题在特定区域。
若所有区域都检测不到, 说明模型权重有问题。
"""
import sys, os, io, numpy as np, rasterio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()
# 如需代理，取消注释并填入代理地址
# os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7890'
# os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'
# os.environ['NO_PROXY'] = 'localhost,127.0.0.1'

import ee
import torch
from model.config import InferenceConfig
from