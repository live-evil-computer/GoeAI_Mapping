"""
DeepLabV3+ 语义分割模型 — ASPP + Decoder 结构

输入: (B, 64, H, W) — 64维卫星嵌入
输出: (B, 2, H, W) — 二分类 (背景/水稻)

实现参考: Rethinking Atrous Convolution for Semantic Image Segmentation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register_architecture


class _ASPPConv(nn.Module):
    """ASPP 中的一个空洞卷积分支"""
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class _ASPPPooling(nn.Module):
    """ASPP 中的全局平均池化分支"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        size = x.shape[2:]
        pool = self.gap(x)
        out = self.conv(pool)
        return F.interpolate(out, size=size, mode='bilinear', align_corners=False)


class _ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling"""
    def __init__(self, in_channels, out_channels=256, dilations=(6, 12, 18)):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.conv2 = _ASPPConv(in_channels, out_channels, dilations[0])
        self.conv3 = _ASPPConv(in_channels, out_channels, dilations[1])
        self.conv4 = _ASPPConv(in_channels, out_channels, dilations[2])
        self.pool = _ASPPPooling(in_channels, out_channels)

        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.conv3(x)
        x4 = self.conv4(x)
        x5 = self.pool(x)
        return self.project(torch.cat([x1, x2, x3, x4, x5], dim=1))


class _Decoder(nn.Module):
    """DeepLabV3+ 解码器 — 融合低层特征"""
    def __init__(self, low_level_channels, num_classes):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(low_level_channels, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.last_conv = nn.Sequential(
            nn.Conv2d(304, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(256, num_classes, 1),
        )

    def forward(self, x, low_level_feat):
        low_level_feat = self.conv1(low_level_feat)
        x = F.interpolate(x, size=low_level_feat.shape[2:], mode='bilinear', align_corners=False)
        return self.last_conv(torch.cat([x, low_level_feat], dim=1))


@register_architecture("deeplabv3")
class DeepLabV3Plus(nn.Module):
    """
    DeepLabV3+ 语义分割模型 (轻量版)

    使用较小的 backbone (简化 ResNet 风格) 适配 64 通道卫星嵌入。
    参数量约 12M，与 UNet 相当。
    """
    def __init__(self, in_channels=64, num_classes=2):
        super().__init__()

        # 编码器主干 (轻量 ResNet 风格)
        # 64 → 64 (低层特征，用于 decoder)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.pool1 = nn.MaxPool2d(2)  # 1/2

        # 64 → 128
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.pool2 = nn.MaxPool2d(2)  # 1/4

        # 128 → 256
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.pool3 = nn.MaxPool2d(2)  # 1/8

        # 256 → 512
        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        # ASPP (输入 512 通道)
        self.aspp = _ASPP(512, 256, dilations=(6, 12, 18))

        # 解码器
        self.decoder = _Decoder(128, num_classes)  # conv2 的输出是 128 通道

    def forward(self, x):
        # 编码器
        low_level = self.conv1(x)     # 64ch, 1x
        x = self.pool1(low_level)

        x = self.conv2(x)             # 128ch, 1/2
        low_level2 = x                # 用于 decoder
        x = self.pool2(x)

        x = self.conv3(x)             # 256ch, 1/4
        x = self.pool3(x)

        x = self.conv4(x)             # 512ch, 1/8

        # ASPP
        x = self.aspp(x)              # 256ch, 1/8

        # 解码器 (上采样回 1/2)
        x = self.decoder(x, low_level2)

        # 上采样回原始尺寸
        x = F.interpolate(x, size=low_level.shape[2:], mode='bilinear', align_corners=False)

        return x
