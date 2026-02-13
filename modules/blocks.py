"""卷积块变体：DoubleConv / ResBlock / AtrousBottleneck"""
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """标准双卷积块: Conv-BN-ReLU x2"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ResBlock(nn.Module):
    """残差卷积块: 双卷积 + shortcut 残差连接
    如果 in_ch != out_ch，用 1x1 卷积做 shortcut 对齐。
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.conv(x) + self.shortcut(x))


class AtrousBottleneck(nn.Module):
    """空洞卷积 Bottleneck：使用多个 dilation rate 并行提取多尺度特征，
    类似 ASPP (Atrous Spatial Pyramid Pooling) 的简化版。
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        mid = out_ch // 4
        # 4 个不同 dilation 的分支
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(mid), nn.ReLU(inplace=True),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(mid), nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(mid), nn.ReLU(inplace=True),
        )
        self.branch4 = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=8, dilation=8, bias=False),
            nn.BatchNorm2d(mid), nn.ReLU(inplace=True),
        )
        # 融合
        self.fuse = nn.Sequential(
            nn.Conv2d(mid * 4, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        out = torch.cat([
            self.branch1(x), self.branch2(x),
            self.branch3(x), self.branch4(x),
        ], dim=1)
        return self.fuse(out)
