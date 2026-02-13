"""跳跃连接变体：Cat / Add / AttentionGate / SE"""
import torch
import torch.nn as nn


class CatSkip(nn.Module):
    """标准 Concatenation 跳跃连接（原版 U-Net）。
    拼接后通道翻倍，由后续 conv block 降回。
    输出通道 = encoder_ch + decoder_ch
    """
    def __init__(self, enc_ch, dec_ch):
        super().__init__()
        # 无额外参数

    def forward(self, enc_feat, dec_feat):
        return torch.cat([dec_feat, enc_feat], dim=1)

    @staticmethod
    def out_channels(enc_ch, dec_ch):
        """拼接后的通道数"""
        return enc_ch + dec_ch


class AddSkip(nn.Module):
    """逐元素相加跳跃连接。
    如果 enc_ch != dec_ch，用 1x1 卷积对齐通道。
    输出通道 = dec_ch
    """
    def __init__(self, enc_ch, dec_ch):
        super().__init__()
        self.align = (
            nn.Conv2d(enc_ch, dec_ch, 1, bias=False)
            if enc_ch != dec_ch
            else nn.Identity()
        )
        self._out_ch = dec_ch

    def forward(self, enc_feat, dec_feat):
        return dec_feat + self.align(enc_feat)

    def out_channels(self, enc_ch, dec_ch):
        return self._out_ch


class AttentionGate(nn.Module):
    """Attention Gate 跳跃连接 (Oktay et al., 2018)。
    用解码器特征作为 gating signal，对编码器特征做空间注意力，
    抑制不相关区域，增强目标相关特征。

    g (gating): 来自解码器（上采样后）
    x (input):  来自编码器 (skip)
    输出通道 = enc_ch + dec_ch (最终仍做 cat)
    """
    def __init__(self, enc_ch, dec_ch):
        super().__init__()
        inter_ch = enc_ch // 2 if enc_ch >= 2 else 1
        self.W_g = nn.Sequential(
            nn.Conv2d(dec_ch, inter_ch, 1, bias=False),
            nn.BatchNorm2d(inter_ch),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(enc_ch, inter_ch, 1, bias=False),
            nn.BatchNorm2d(inter_ch),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_ch, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, enc_feat, dec_feat):
        g = self.W_g(dec_feat)
        x = self.W_x(enc_feat)
        attn = self.psi(self.relu(g + x))  # 空间注意力图
        enc_attended = enc_feat * attn       # 加权编码器特征
        return torch.cat([dec_feat, enc_attended], dim=1)

    @staticmethod
    def out_channels(enc_ch, dec_ch):
        return enc_ch + dec_ch


class SESkip(nn.Module):
    """Squeeze-and-Excitation 通道注意力跳跃连接。
    先 cat 拼接，再用 SE 模块做通道注意力重标定，
    让网络学习哪些通道更重要。
    """
    def __init__(self, enc_ch, dec_ch, reduction=16):
        super().__init__()
        total_ch = enc_ch + dec_ch
        mid = max(total_ch // reduction, 1)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(total_ch, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, total_ch, bias=False),
            nn.Sigmoid(),
        )
        self._total_ch = total_ch

    def forward(self, enc_feat, dec_feat):
        merged = torch.cat([dec_feat, enc_feat], dim=1)
        scale = self.se(merged).unsqueeze(-1).unsqueeze(-1)
        return merged * scale

    @staticmethod
    def out_channels(enc_ch, dec_ch):
        return enc_ch + dec_ch
