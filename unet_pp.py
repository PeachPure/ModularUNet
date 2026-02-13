"""U-Net++ (Nested U-Net) 实现
Zhou et al., 2018 - "UNet++: A Nested U-Net Architecture for Medical Image Segmentation"

核心思想：在 encoder 和 decoder 之间插入密集嵌套的中间节点，
每个节点接收同层之前所有节点的 dense skip connections，
实现多尺度特征的渐进融合。

结构示意 (depth=4):

  X_0,0 ──── X_0,1 ──── X_0,2 ──── X_0,3 ──── X_0,4
    |    ╲      |    ╲      |    ╲      |
  X_1,0 ──── X_1,1 ──── X_1,2 ──── X_1,3
    |    ╲      |    ╲      |
  X_2,0 ──── X_2,1 ──── X_2,2
    |    ╲      |
  X_3,0 ──── X_3,1
    |
  X_4,0 (bottleneck)

X_i,j 表示第 i 层深度、第 j 列的节点。
每个节点 X_i,j (j>=1) 接收:
  - X_{i+1,j-1} 的上采样
  - X_i,0 到 X_i,j-1 的所有特征 (dense)
"""
import torch
import torch.nn as nn
from modules.blocks import DoubleConv


class UNetPlusPlus(nn.Module):
    """
    U-Net++ (Nested U-Net)

    参数:
        in_channels:  输入通道 (默认 3)
        num_classes:  输出类别 (默认 2)
        base_ch:      基础通道数 (默认 64)
        depth:        编码器深度 (默认 4)
        deep_supervision: 是否使用深度监督 (默认 False)
    """
    def __init__(self, in_channels=3, num_classes=2, base_ch=64,
                 depth=4, deep_supervision=False):
        super().__init__()
        self.depth = depth
        self.deep_supervision = deep_supervision

        # 每层通道数
        channels = [base_ch * (2 ** i) for i in range(depth + 1)]

        self.pool = nn.MaxPool2d(2)

        # 构建所有节点的 conv block
        # conv_blocks[i][j] 对应 X_i,j
        self.conv_blocks = nn.ModuleDict()
        self.ups = nn.ModuleDict()

        for i in range(depth + 1):
            # j=0 列：编码器
            if i == 0:
                self.conv_blocks[f'{i}_0'] = DoubleConv(in_channels, channels[0])
            else:
                self.conv_blocks[f'{i}_0'] = DoubleConv(channels[i - 1], channels[i])

        # j>=1 的中间节点和解码器节点
        for j in range(1, depth + 1):
            for i in range(depth - j + 1):
                # 输入通道：
                #   - 来自下一层 X_{i+1,j-1} 上采样后的通道 = channels[i]
                #   - 来自同层 X_i,0..j-1 的 dense cat = channels[i] * j
                in_ch = channels[i] * (j + 1)  # j 个同层 + 1 个上采样
                self.conv_blocks[f'{i}_{j}'] = DoubleConv(in_ch, channels[i])
                # 上采样：从 channels[i+1] -> channels[i]
                self.ups[f'{i}_{j}'] = nn.ConvTranspose2d(
                    channels[i + 1], channels[i], kernel_size=2, stride=2
                )

        # 输出头
        if deep_supervision:
            self.heads = nn.ModuleList([
                nn.Conv2d(channels[0], num_classes, 1)
                for _ in range(depth)
            ])
        else:
            self.head = nn.Conv2d(channels[0], num_classes, 1)

    def forward(self, x):
        # 存储所有节点输出: features[i][j] = X_i,j
        features = [[None] * (self.depth + 1) for _ in range(self.depth + 1)]

        # 编码器路径 (j=0 列)
        for i in range(self.depth + 1):
            if i == 0:
                features[i][0] = self.conv_blocks['0_0'](x)
            else:
                features[i][0] = self.conv_blocks[f'{i}_0'](
                    self.pool(features[i - 1][0])
                )

        # 中间节点和解码器 (j>=1)
        for j in range(1, self.depth + 1):
            for i in range(self.depth - j + 1):
                # 上采样来自 X_{i+1, j-1}
                up = self.ups[f'{i}_{j}'](features[i + 1][j - 1])
                # Dense skip: 同层之前所有列的特征
                dense = [features[i][k] for k in range(j)]
                cat_input = torch.cat([up] + dense, dim=1)
                features[i][j] = self.conv_blocks[f'{i}_{j}'](cat_input)

        # 输出
        if self.deep_supervision and self.training:
            outputs = [
                self.heads[j](features[0][j + 1])
                for j in range(self.depth)
            ]
            return outputs  # list of [B, C, H, W]
        else:
            if self.deep_supervision:
                return self.heads[-1](features[0][self.depth])
            return self.head(features[0][self.depth])


if __name__ == '__main__':
    model = UNetPlusPlus(depth=4, deep_supervision=False)
    dummy = torch.randn(1, 3, 256, 256)
    out = model(dummy)
    print(f"Output shape: {out.shape}")
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {params:,}")
