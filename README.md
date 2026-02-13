# U-Net Variant Research Platform

[中文版](#中文说明) | [English](#english)

---

## English

### Introduction

A modular **U-Net variant research platform** for image segmentation. All encoder blocks, downsampling, upsampling, skip connections, and bottleneck layers are implemented as interchangeable modules, allowing free combination via parameters or a PyQt5 GUI. Includes U-Net++ implementation.

Tested on the **Oxford-IIIT Pet Dataset** for binary pet segmentation.

### Features

- Modular design: mix and match blocks, samplers, skip connections, bottleneck
- 11+ architecture variants from a single configurable model
- U-Net++ with optional deep supervision
- PyQt5 GUI: configure, train, predict, and compare experiments visually
- Real-time training curves (Loss / mIoU)
- Multi-variant comparison experiments with side-by-side plots
- Adjustable encoder depth (3 / 4 / 5 levels)

### Project Structure

```
U-Net-Variants/
├── gui_app.py                 # PyQt5 GUI entry point
├── main_variants.py           # CLI: test all variant combinations
├── unet_flexible.py           # FlexibleUNet: configurable model
├── unet_pp.py                 # U-Net++ (Nested U-Net)
├── dataset.py                 # Oxford-IIIT Pet Dataset loader
├── modules/
│   ├── __init__.py
│   ├── blocks.py              # DoubleConv / ResBlock / AtrousBottleneck
│   ├── samplers.py            # MaxPool / StridedConv / ConvTranspose / Bilinear
│   └── skip_connections.py    # Cat / Add / AttentionGate / SE
├── test_100/                  # Sample data (100 images + masks)
│   ├── images/
│   └── masks/
├── checkpoints/               # Saved weights (auto-created)
├── requirements.txt
└── README.md
```

### Requirements

```bash
pip install -r requirements.txt
```

### Quick Start

#### 1. Prepare Dataset

The project includes 100 sample images from Oxford-IIIT Pet Dataset in `test_100/`. To use the full dataset, download from [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) and organize as:

```
data_dir/
├── images/        # .jpg images
└── masks/         # .png trimap masks
```

#### 2. Test All Variants (CLI)

```bash
python main_variants.py
```

Runs forward pass on all representative variant combinations and prints parameter counts.

#### 3. Launch GUI

```bash
python gui_app.py
```

The GUI has 4 tabs:

| Tab | Function |
|-----|----------|
| Model Config | Select variant combination, test forward pass, view parameter count |
| Training | Set hyperparameters, train with real-time Loss/mIoU curves |
| Prediction | Load weights, visualize Image / Ground Truth / Prediction |
| Comparison | Train multiple variants sequentially, compare curves side by side |

#### Screenshots

**Model Config** — Select and test variant combinations

![Model Config](Fig/1.png)

**Training** — Real-time loss and mIoU curves

![Training](Fig/2.png)

**Prediction** — Visualize segmentation results

![Prediction](Fig/3.png)

**Comparison** — Multi-variant side-by-side comparison

![Comparison](Fig/4.png)

#### 4. Use in Code

```python
from unet_flexible import FlexibleUNet
from unet_pp import UNetPlusPlus

# Standard U-Net
model = FlexibleUNet()

# ResUNet + Attention Gate + Atrous Bottleneck
model = FlexibleUNet(
    block_type='res_block',
    down_type='strided_conv',
    up_type='bilinear',
    skip_type='attention',
    bottleneck_type='atrous',
    depth=4,
)

# U-Net++
model = UNetPlusPlus(depth=4, deep_supervision=True)
```

### Available Modules

#### Conv Blocks (`block_type`)

| Module | Description |
|--------|-------------|
| `double_conv` | Standard double convolution (Conv-BN-ReLU x2) |
| `res_block` | Residual block with shortcut connection |

#### Downsampling (`down_type`)

| Module | Description |
|--------|-------------|
| `maxpool` | Max pooling 2x2 |
| `strided_conv` | Learnable stride-2 convolution |

#### Upsampling (`up_type`)

| Module | Description |
|--------|-------------|
| `conv_transpose` | Transposed convolution |
| `bilinear` | Bilinear interpolation + 1x1 conv |

#### Skip Connections (`skip_type`)

| Module | Description |
|--------|-------------|
| `cat` | Channel concatenation (original U-Net) |
| `add` | Element-wise addition |
| `attention` | Attention Gate (Oktay et al., 2018) |
| `se` | Squeeze-and-Excitation channel attention |

#### Bottleneck (`bottleneck_type`)

| Module | Description |
|--------|-------------|
| `double_conv` | Standard double convolution |
| `res_block` | Residual block |
| `atrous` | Multi-scale atrous convolution (dilation 1,2,4,8) |

### Model Architecture

```
Input → [Encoder x depth] → Bottleneck → [Decoder x depth] → 1x1 Conv → Output
             ↓                                  ↑
         Downsample                          Upsample
             └──────── Skip Connection ─────────┘
```

Each component (Encoder block, Downsample, Upsample, Skip, Bottleneck) is independently configurable.

### Default Parameters

| Parameter | Value |
|-----------|-------|
| Input Size | 256 x 256 |
| In Channels | 3 |
| Num Classes | 2 |
| Base Channels | 64 |
| Depth | 4 |
| Optimizer | Adam |
| Learning Rate | 1e-4 |
| Scheduler | ReduceLROnPlateau |
| Loss | CrossEntropyLoss |

### License

This project is for educational and research purposes.

---

## 中文说明

### 简介

一个模块化的 **U-Net 变体科研实验平台**，用于图像分割任务。编码器卷积块、下采样、上采样、跳跃连接、Bottleneck 均实现为可替换模块，支持通过参数或 PyQt5 图形界面自由组合。包含 U-Net++ 实现。

在 **Oxford-IIIT Pet Dataset** 上进行宠物二分类分割测试。

### 特性

- 模块化设计：卷积块、采样器、跳跃连接、Bottleneck 自由搭配
- 单一可配置模型产生 11+ 种架构变体
- U-Net++ 支持可选深度监督
- PyQt5 图形界面：配置、训练、预测、对比实验一站式完成
- 训练过程实时绘制 Loss / mIoU 曲线
- 多变体对比实验，曲线并排展示
- 编码器深度可调（3 / 4 / 5 层）

### 项目结构

```
U-Net-Variants/
├── gui_app.py                 # PyQt5 图形界面入口
├── main_variants.py           # 命令行：测试所有变体组合
├── unet_flexible.py           # FlexibleUNet 可配置模型
├── unet_pp.py                 # U-Net++（嵌套 U-Net）
├── dataset.py                 # Oxford-IIIT Pet 数据集加载器
├── modules/
│   ├── __init__.py
│   ├── blocks.py              # DoubleConv / ResBlock / AtrousBottleneck
│   ├── samplers.py            # MaxPool / StridedConv / ConvTranspose / Bilinear
│   └── skip_connections.py    # Cat / Add / AttentionGate / SE
├── test_100/                  # 示例数据（100张图片+掩码）
│   ├── images/
│   └── masks/
├── checkpoints/               # 保存权重（自动创建）
├── requirements.txt
└── README.md
```

### 环境依赖

```bash
pip install -r requirements.txt
```

### 快速开始

#### 1. 准备数据集

项目包含 Oxford-IIIT Pet Dataset 的 100 张样本图片，位于 `test_100/`。如需使用完整数据集，从 [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) 下载并组织为：

```
data_dir/
├── images/        # .jpg 图片
└── masks/         # .png 三元掩码
```

#### 2. 测试所有变体（命令行）

```bash
python main_variants.py
```

对所有代表性变体组合运行前向传播，输出参数量。

#### 3. 启动图形界面

```bash
python gui_app.py
```

界面包含 4 个标签页：

| 标签页 | 功能 |
|--------|------|
| 模型配置 | 选择变体组合，测试前向传播，查看参数量 |
| 训练 | 设置超参数，实时显示 Loss/mIoU 曲线 |
| 预测可视化 | 加载权重，展示 图片 / 真值 / 预测 三列对比 |
| 对比实验 | 顺序训练多个变体，横向对比曲线 |

#### 界面截图

**模型配置** — 选择并测试变体组合

![模型配置](Fig/1.png)

**训练** — 实时 Loss 和 mIoU 曲线

![训练](Fig/2.png)

**预测可视化** — 分割结果可视化

![预测可视化](Fig/3.png)

**对比实验** — 多变体横向对比

![对比实验](Fig/4.png)

#### 4. 代码调用

```python
from unet_flexible import FlexibleUNet
from unet_pp import UNetPlusPlus

# 标准 U-Net
model = FlexibleUNet()

# ResUNet + 注意力门 + 空洞 Bottleneck
model = FlexibleUNet(
    block_type='res_block',
    down_type='strided_conv',
    up_type='bilinear',
    skip_type='attention',
    bottleneck_type='atrous',
    depth=4,
)

# U-Net++
model = UNetPlusPlus(depth=4, deep_supervision=True)
```

### 可用模块

#### 卷积块 (`block_type`)

| 模块 | 说明 |
|------|------|
| `double_conv` | 标准双卷积（Conv-BN-ReLU x2） |
| `res_block` | 残差块，带 shortcut 连接 |

#### 下采样 (`down_type`)

| 模块 | 说明 |
|------|------|
| `maxpool` | 2x2 最大池化 |
| `strided_conv` | 可学习的 stride=2 卷积 |

#### 上采样 (`up_type`)

| 模块 | 说明 |
|------|------|
| `conv_transpose` | 转置卷积 |
| `bilinear` | 双线性插值 + 1x1 卷积 |

#### 跳跃连接 (`skip_type`)

| 模块 | 说明 |
|------|------|
| `cat` | 通道拼接（原版 U-Net） |
| `add` | 逐元素相加 |
| `attention` | 注意力门控（Oktay et al., 2018） |
| `se` | Squeeze-and-Excitation 通道注意力 |

#### Bottleneck (`bottleneck_type`)

| 模块 | 说明 |
|------|------|
| `double_conv` | 标准双卷积 |
| `res_block` | 残差块 |
| `atrous` | 多尺度空洞卷积（dilation 1,2,4,8） |

### 模型架构

```
输入 → [编码器 x depth] → Bottleneck → [解码器 x depth] → 1x1 Conv → 输出
            ↓                                  ↑
          下采样                              上采样
            └──────── 跳跃连接 ────────────────┘
```

每个组件（编码器块、下采样、上采样、跳跃连接、Bottleneck）均可独立配置。

### 默认参数

| 参数 | 值 |
|------|-----|
| 输入尺寸 | 256 x 256 |
| 输入通道 | 3 |
| 类别数 | 2 |
| 基础通道数 | 64 |
| 深度 | 4 |
| 优化器 | Adam |
| 学习率 | 1e-4 |
| 调度器 | ReduceLROnPlateau |
| 损失函数 | CrossEntropyLoss |

### 许可证

本项目仅供学习与科研使用。

---

## Acknowledgements / 致谢

- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597) (Ronneberger et al., 2015)
- [U-Net++: A Nested U-Net Architecture](https://arxiv.org/abs/1807.10165) (Zhou et al., 2018)
- [Attention U-Net](https://arxiv.org/abs/1804.03999) (Oktay et al., 2018)
- [Squeeze-and-Excitation Networks](https://arxiv.org/abs/1709.01507) (Hu et al., 2018)
- [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)
- [PyTorch](https://pytorch.org/)
