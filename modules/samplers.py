"""上/下采样变体"""
import torch.nn as nn


# ────────────────── 下采样 ──────────────────

class MaxPoolDown(nn.Module):
    """标准 MaxPool 2x2 下采样"""
    def __init__(self, in_ch=None):
        super().__init__()
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        return self.pool(x)


class StridedConvDown(nn.Module):
    """Strided Convolution 下采样: 用 stride=2 的卷积代替 MaxPool，
    让网络学习如何下采样而非硬编码 max 操作。
    """
    def __init__(self, in_ch):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.down(x)


# ────────────────── 上采样 ──────────────────

class ConvTransposeUp(nn.Module):
    """转置卷积上采样 (标准 U-Net)"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)

    def forward(self, x):
        return self.up(x)


class BilinearUp(nn.Module):
    """双线性插值上采样 + 1x1 卷积降通道。
    避免转置卷积的棋盘格伪影。
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(self.up(x))
