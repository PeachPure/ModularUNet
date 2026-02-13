"""
U-Net 变体总览 & 测试入口

列举所有模块组合，验证前向传播，统计参数量。
可直接运行: python main_variants.py
"""
import torch
from itertools import product
from unet_flexible import FlexibleUNet, count_params
from unet_pp import UNetPlusPlus


def test_flexible_variants():
    """测试 FlexibleUNet 的所有组合"""
    block_types = ['double_conv', 'res_block']
    down_types = ['maxpool', 'strided_conv']
    up_types = ['conv_transpose', 'bilinear']
    skip_types = ['cat', 'add', 'attention', 'se']
    bottleneck_types = ['double_conv', 'res_block', 'atrous']
    depths = [3, 4, 5]

    dummy = torch.randn(1, 3, 256, 256)

    print("=" * 90)
    print("FlexibleUNet 变体测试")
    print("=" * 90)

    # 全组合太多 (2*2*2*4*3*3 = 288)，选有代表性的组合
    representative_combos = [
        # (名称, block, down, up, skip, bottleneck, depth)
        ("标准 UNet (baseline)",
         'double_conv', 'maxpool', 'conv_transpose', 'cat', 'double_conv', 4),
        ("ResUNet + MaxPool",
         'res_block', 'maxpool', 'conv_transpose', 'cat', 'res_block', 4),
        ("Strided + Bilinear",
         'double_conv', 'strided_conv', 'bilinear', 'cat', 'double_conv', 4),
        ("Attention Gate UNet",
         'double_conv', 'maxpool', 'conv_transpose', 'attention', 'double_conv', 4),
        ("SE Skip UNet",
         'double_conv', 'maxpool', 'conv_transpose', 'se', 'double_conv', 4),
        ("Add Skip UNet",
         'double_conv', 'maxpool', 'conv_transpose', 'add', 'double_conv', 4),
        ("Atrous Bottleneck UNet",
         'double_conv', 'maxpool', 'conv_transpose', 'cat', 'atrous', 4),
        ("ResUNet + Atrous + Attention",
         'res_block', 'strided_conv', 'bilinear', 'attention', 'atrous', 4),
        ("浅层 UNet (depth=3)",
         'double_conv', 'maxpool', 'conv_transpose', 'cat', 'double_conv', 3),
        ("深层 UNet (depth=5)",
         'double_conv', 'maxpool', 'conv_transpose', 'cat', 'double_conv', 5),
        ("全变体组合 (ResBlock+Strided+Bilinear+SE+Atrous)",
         'res_block', 'strided_conv', 'bilinear', 'se', 'atrous', 4),
    ]

    results = []
    for name, block, down, up, skip, bneck, depth in representative_combos:
        try:
            model = FlexibleUNet(
                block_type=block, down_type=down, up_type=up,
                skip_type=skip, bottleneck_type=bneck, depth=depth,
            )
            out = model(dummy)
            params = count_params(model)
            status = "OK"
            shape = str(out.shape)
            results.append((name, params, shape, status,
                            block, down, up, skip, bneck, depth))
        except Exception as e:
            results.append((name, 0, "-", f"FAIL: {e}",
                            block, down, up, skip, bneck, depth))

    # 打印结果表格
    print(f"\n{'名称':<42} {'参数量':>12} {'输出形状':>22} {'状态':>6}")
    print("-" * 90)
    for name, params, shape, status, *_ in results:
        params_str = f"{params:,}" if params else "-"
        print(f"{name:<42} {params_str:>12} {shape:>22} {status:>6}")

    print(f"\n配置组件说明:")
    print(f"  block_type:      double_conv (标准双卷积) | res_block (残差块)")
    print(f"  down_type:       maxpool (最大池化) | strided_conv (步长卷积)")
    print(f"  up_type:         conv_transpose (转置卷积) | bilinear (双线性插值)")
    print(f"  skip_type:       cat (拼接) | add (相加) | attention (注意力门) | se (通道注意力)")
    print(f"  bottleneck_type: double_conv | res_block | atrous (空洞卷积)")
    print(f"  depth:           3 / 4 / 5 (编码器层数)")

    return results


def test_unetpp():
    """测试 U-Net++"""
    dummy = torch.randn(1, 3, 256, 256)

    print("\n" + "=" * 90)
    print("U-Net++ 变体测试")
    print("=" * 90)

    configs = [
        ("U-Net++ (depth=4)", 4, False),
        ("U-Net++ (depth=3)", 3, False),
        ("U-Net++ (depth=4, deep_sup)", 4, True),
    ]

    for name, depth, ds in configs:
        model = UNetPlusPlus(depth=depth, deep_supervision=ds)
        if ds:
            model.train()
        out = model(dummy)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if isinstance(out, list):
            shapes = [str(o.shape) for o in out]
            print(f"{name:<40} 参数: {params:>12,}  输出: {shapes}")
        else:
            print(f"{name:<40} 参数: {params:>12,}  输出: {out.shape}")


if __name__ == '__main__':
    test_flexible_variants()
    test_unetpp()

    print("\n" + "=" * 90)
    print("使用示例:")
    print("=" * 90)
    print("""
from unet_flexible import FlexibleUNet
from unet_pp import UNetPlusPlus

# 示例 1: 标准 UNet
model = FlexibleUNet()

# 示例 2: ResUNet + 注意力门 + 空洞 Bottleneck
model = FlexibleUNet(
    block_type='res_block',
    down_type='strided_conv',
    up_type='bilinear',
    skip_type='attention',
    bottleneck_type='atrous',
    depth=4,
)

# 示例 3: U-Net++
model = UNetPlusPlus(depth=4, deep_supervision=True)

# 接入 train.py 训练时只需替换模型即可
""")
