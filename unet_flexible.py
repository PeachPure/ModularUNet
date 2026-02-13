"""灵活可配置 U-Net：通过参数选择不同的 block / 采样 / 跳跃连接组合"""
import torch
import torch.nn as nn
from modules.blocks import DoubleConv, ResBlock, AtrousBottleneck
from modules.samplers import MaxPoolDown, StridedConvDown, ConvTransposeUp, BilinearUp
from modules.skip_connections import CatSkip, AddSkip, AttentionGate, SESkip


# ────── 注册表 ──────
BLOCK_REGISTRY = {
    'double_conv': DoubleConv,
    'res_block': ResBlock,
}

DOWN_REGISTRY = {
    'maxpool': MaxPoolDown,
    'strided_conv': StridedConvDown,
}

UP_REGISTRY = {
    'conv_transpose': ConvTransposeUp,
    'bilinear': BilinearUp,
}

SKIP_REGISTRY = {
    'cat': CatSkip,
    'add': AddSkip,
    'attention': AttentionGate,
    'se': SESkip,
}

BOTTLENECK_REGISTRY = {
    'double_conv': DoubleConv,
    'res_block': ResBlock,
    'atrous': AtrousBottleneck,
}


class FlexibleUNet(nn.Module):
    """
    可配置 U-Net。

    参数:
        in_channels:  输入图像通道 (默认 3)
        num_classes:  输出类别数 (默认 2)
        depth:        编码器层数 (3 / 4 / 5，默认 4)
        base_ch:      第一层通道数 (默认 64)
        block_type:   卷积块类型 'double_conv' | 'res_block'
        down_type:    下采样类型 'maxpool' | 'strided_conv'
        up_type:      上采样类型 'conv_transpose' | 'bilinear'
        skip_type:    跳跃连接类型 'cat' | 'add' | 'attention' | 'se'
        bottleneck_type: bottleneck 类型 'double_conv' | 'res_block' | 'atrous'
    """

    def __init__(
        self,
        in_channels=3,
        num_classes=2,
        depth=4,
        base_ch=64,
        block_type='double_conv',
        down_type='maxpool',
        up_type='conv_transpose',
        skip_type='cat',
        bottleneck_type='double_conv',
    ):
        super().__init__()
        assert depth in (3, 4, 5), "depth 必须为 3, 4 或 5"

        Block = BLOCK_REGISTRY[block_type]
        DownCls = DOWN_REGISTRY[down_type]
        UpCls = UP_REGISTRY[up_type]
        SkipCls = SKIP_REGISTRY[skip_type]
        BneckCls = BOTTLENECK_REGISTRY[bottleneck_type]

        self.depth = depth
        self.skip_type = skip_type

        # ────── 编码器 ──────
        channels = [base_ch * (2 ** i) for i in range(depth)]
        # channels 示例 (depth=4): [64, 128, 256, 512]

        self.encoders = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        prev_ch = in_channels
        for i, ch in enumerate(channels):
            self.encoders.append(Block(prev_ch, ch))
            if i < depth:  # 每层后面跟一个下采样（最后一层后面是 bottleneck 前的下采样）
                self.downsamples.append(DownCls(ch))
            prev_ch = ch

        # ────── Bottleneck ──────
        bneck_ch = channels[-1] * 2  # 例如 512 -> 1024
        self.bottleneck = BneckCls(channels[-1], bneck_ch)

        # ────── 解码器 ──────
        self.upsamples = nn.ModuleList()
        self.skips = nn.ModuleList()
        self.decoders = nn.ModuleList()

        dec_in_ch = bneck_ch
        for i in reversed(range(depth)):
            enc_ch = channels[i]
            up_out_ch = enc_ch  # 上采样目标通道与对应编码器一致
            self.upsamples.append(UpCls(dec_in_ch, up_out_ch))

            # skip connection
            skip = SkipCls(enc_ch, up_out_ch)
            self.skips.append(skip)

            # skip 后的通道数
            if hasattr(skip, 'out_channels'):
                if callable(skip.out_channels):
                    merged_ch = skip.out_channels(enc_ch, up_out_ch)
                else:
                    merged_ch = skip.out_channels
            else:
                merged_ch = up_out_ch  # AddSkip 等无 out_channels 的默认

            self.decoders.append(Block(merged_ch, enc_ch))
            dec_in_ch = enc_ch

        # ────── 输出头 ──────
        self.head = nn.Conv2d(channels[0], num_classes, kernel_size=1)

    def forward(self, x):
        # 编码
        enc_feats = []
        for i in range(self.depth):
            x = self.encoders[i](x)
            enc_feats.append(x)
            x = self.downsamples[i](x)

        # Bottleneck
        x = self.bottleneck(x)

        # 解码
        for i in range(self.depth):
            x = self.upsamples[i](x)
            enc = enc_feats[self.depth - 1 - i]
            x = self.skips[i](enc, x)  # skip(enc_feat, dec_feat)
            x = self.decoders[i](x)

        return self.head(x)


def count_params(model):
    """统计可训练参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    # 快速测试
    model = FlexibleUNet(
        block_type='res_block',
        down_type='strided_conv',
        up_type='bilinear',
        skip_type='attention',
        bottleneck_type='atrous',
        depth=4,
    )
    dummy = torch.randn(1, 3, 256, 256)
    out = model(dummy)
    print(f"Output shape: {out.shape}")
    print(f"Parameters: {count_params(model):,}")
