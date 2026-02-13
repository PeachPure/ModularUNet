"""
U-Net Variant Research Platform — PyQt5 GUI
U-Net 变体科研实验平台

Features / 功能:
  1. Model Config / 模型配置
  2. Training / 训练
  3. Prediction / 预测可视化
  4. Comparison / 对比实验
  5. Chinese / English toggle / 中英文切换
"""

import sys
import os
import random
import traceback

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QTabWidget,
    QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout,
    QLabel, QComboBox, QSpinBox, QDoubleSpinBox, QPushButton,
    QFileDialog, QTextEdit, QGroupBox, QCheckBox, QProgressBar,
    QScrollArea, QSplitter, QMessageBox, QListWidget, QListWidgetItem,
    QAbstractItemView, QAction, QToolBar,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont

import matplotlib
matplotlib.use('Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from dataset import PetSegDataset
from unet_flexible import FlexibleUNet, count_params
from unet_pp import UNetPlusPlus


# ══════════════════════════ 国际化 / i18n ══════════════════════════

TRANSLATIONS = {
    # ── 主窗口 ──
    'window_title':        {'zh': 'U-Net 变体科研实验平台', 'en': 'U-Net Variant Research Platform'},
    'tab_config':          {'zh': '模型配置', 'en': 'Model Config'},
    'tab_train':           {'zh': '训练', 'en': 'Training'},
    'tab_predict':         {'zh': '预测可视化', 'en': 'Prediction'},
    'tab_compare':         {'zh': '对比实验', 'en': 'Comparison'},
    'status_device':       {'zh': '设备', 'en': 'Device'},
    'lang_label':          {'zh': '语言 / Lang:', 'en': 'Lang / 语言:'},

    # ── 模型配置面板 ──
    'model_config':        {'zh': '模型配置', 'en': 'Model Config'},
    'model_type':          {'zh': '模型类型:', 'en': 'Model Type:'},
    'block_type':          {'zh': '卷积块 (block):', 'en': 'Conv Block:'},
    'down_type':           {'zh': '下采样 (down):', 'en': 'Downsample:'},
    'up_type':             {'zh': '上采样 (up):', 'en': 'Upsample:'},
    'skip_type':           {'zh': '跳跃连接 (skip):', 'en': 'Skip Conn:'},
    'bottleneck_type':     {'zh': 'Bottleneck:', 'en': 'Bottleneck:'},
    'depth_label':         {'zh': '深度 (depth):', 'en': 'Depth:'},

    # ── Tab1: 配置 ──
    'test_forward':        {'zh': '测试前向传播', 'en': 'Test Forward Pass'},
    'forward_pass_ok':     {'zh': '前向传播测试通过', 'en': 'Forward pass OK'},
    'model_label':         {'zh': '模型', 'en': 'Model'},
    'params_label':        {'zh': '参数量', 'en': 'Parameters'},
    'input_label':         {'zh': '输入', 'en': 'Input'},
    'output_label':        {'zh': '输出', 'en': 'Output'},
    'error_label':         {'zh': '错误', 'en': 'Error'},

    # ── Tab2: 训练 ──
    'train_params':        {'zh': '训练参数', 'en': 'Training Parameters'},
    'data_dir':            {'zh': '数据目录:', 'en': 'Data Dir:'},
    'select_data_dir':     {'zh': '选择数据目录', 'en': 'Select Data Dir'},
    'select':              {'zh': '选择', 'en': 'Select'},
    'start_train':         {'zh': '开始训练', 'en': 'Start Training'},
    'stop_train':          {'zh': '停止训练', 'en': 'Stop Training'},
    'device_label':        {'zh': '设备', 'en': 'Device'},
    'data_dir_log':        {'zh': '数据目录', 'en': 'Data Dir'},
    'train_count':         {'zh': '训练', 'en': 'Train'},
    'test_count':          {'zh': '测试', 'en': 'Test'},
    'train_stopped':       {'zh': '训练被用户终止', 'en': 'Training stopped by user'},
    'train_done':          {'zh': '训练完成', 'en': 'Training done'},
    'train_error':         {'zh': '训练出错', 'en': 'Training error'},

    # ── Tab3: 预测 ──
    'predict_settings':    {'zh': '预测设置', 'en': 'Prediction Settings'},
    'weight_file':         {'zh': '权重:', 'en': 'Weights:'},
    'select_weight':       {'zh': '选择权重文件', 'en': 'Select Weights'},
    'not_selected':        {'zh': '未选择', 'en': 'Not selected'},
    'data_label':          {'zh': '数据:', 'en': 'Data:'},
    'num_samples':         {'zh': '样本数:', 'en': 'Samples:'},
    'run_predict':         {'zh': '运行预测', 'en': 'Run Prediction'},
    'err_select_weight':   {'zh': '请先选择权重文件', 'en': 'Please select a weight file first'},

    # ── Tab4: 对比 ──
    'add_config':          {'zh': '添加实验配置', 'en': 'Add Experiment Config'},
    'compare_ctrl':        {'zh': '对比实验控制', 'en': 'Comparison Control'},
    'add_to_list':         {'zh': '添加到实验列表', 'en': 'Add to List'},
    'experiment_list':     {'zh': '实验列表 (可多选删除):', 'en': 'Experiment List (multi-select to delete):'},
    'remove_selected':     {'zh': '删除选中', 'en': 'Remove Selected'},
    'start_compare':       {'zh': '开始对比实验', 'en': 'Start Comparison'},
    'stop_all':            {'zh': '停止所有', 'en': 'Stop All'},
    'added':               {'zh': '已添加', 'en': 'Added'},
    'dataset_split':       {'zh': '数据集', 'en': 'Dataset'},
    'compare_n_models':    {'zh': '个模型，逐个顺序训练', 'en': ' models, training sequentially'},
    'compare_start':       {'zh': '开始训练', 'en': 'Start training'},
    'all_compare_done':    {'zh': '所有对比实验完成!', 'en': 'All comparison experiments done!'},
    'all_stopped':         {'zh': '所有训练已停止', 'en': 'All training stopped'},
    'need_2_configs':      {'zh': '至少添加 2 个配置才能对比', 'en': 'Add at least 2 configs to compare'},
    'hint':                {'zh': '提示', 'en': 'Hint'},
}

_current_lang = 'zh'


def tr(key):
    entry = TRANSLATIONS.get(key)
    if entry is None:
        return key
    return entry.get(_current_lang, key)


def set_lang(lang):
    global _current_lang
    _current_lang = lang


# ══════════════════════════ 训练线程 ══════════════════════════

def calc_iou(pred, target, num_classes=2):
    ious = []
    pred = pred.view(-1)
    target = target.view(-1)
    for cls in range(num_classes):
        pred_cls = (pred == cls)
        target_cls = (target == cls)
        inter = (pred_cls & target_cls).sum().float()
        union = (pred_cls | target_cls).sum().float()
        ious.append(1.0 if union == 0 else (inter / union).item())
    return sum(ious) / len(ious)


class TrainWorker(QThread):
    epoch_done = pyqtSignal(int, float, float, float, float)
    log_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(str)

    def __init__(self, model, train_loader, test_loader,
                 train_size, test_size,
                 epochs, lr, device, save_dir, run_name):
        super().__init__()
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.train_size = train_size
        self.test_size = test_size
        self.epochs = epochs
        self.lr = lr
        self.device = device
        self.save_dir = save_dir
        self.run_name = run_name
        self._stop_flag = False

    def stop(self):
        self._stop_flag = True

    def run(self):
        try:
            model = self.model.to(self.device)
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, patience=3, factor=0.5)

            best_iou = 0.0
            os.makedirs(self.save_dir, exist_ok=True)

            for epoch in range(1, self.epochs + 1):
                if self._stop_flag:
                    self.log_signal.emit(tr('train_stopped'))
                    break

                model.train()
                train_loss = 0.0
                for imgs, masks in self.train_loader:
                    if self._stop_flag:
                        break
                    imgs, masks = imgs.to(self.device), masks.to(self.device)
                    outputs = model(imgs)
                    if isinstance(outputs, list):
                        loss = sum(criterion(o, masks) for o in outputs) / len(outputs)
                    else:
                        loss = criterion(outputs, masks)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    train_loss += loss.item() * imgs.size(0)
                train_loss /= self.train_size

                model.eval()
                test_loss = 0.0
                total_iou = 0.0
                with torch.no_grad():
                    for imgs, masks in self.test_loader:
                        imgs, masks = imgs.to(self.device), masks.to(self.device)
                        outputs = model(imgs)
                        if isinstance(outputs, list):
                            outputs = outputs[-1]
                        loss = criterion(outputs, masks)
                        test_loss += loss.item() * imgs.size(0)
                        preds = outputs.argmax(dim=1)
                        total_iou += calc_iou(preds, masks) * imgs.size(0)

                test_loss /= self.test_size
                mean_iou = total_iou / self.test_size
                cur_lr = optimizer.param_groups[0]['lr']
                scheduler.step(test_loss)

                self.epoch_done.emit(epoch, train_loss, test_loss, mean_iou, cur_lr)

                if mean_iou > best_iou:
                    best_iou = mean_iou
                    path = os.path.join(self.save_dir, f"{self.run_name}_best.pth")
                    torch.save(model.state_dict(), path)

            path = os.path.join(self.save_dir, f"{self.run_name}_final.pth")
            torch.save(model.state_dict(), path)
            self.finished_signal.emit(
                f"[{self.run_name}] {tr('train_done')}，Best mIoU: {best_iou:.4f}")
        except Exception as e:
            self.finished_signal.emit(f"[{self.run_name}] {tr('train_error')}: {e}")


# ══════════════════════════ 模型配置面板 ══════════════════════════

class ModelConfigPanel(QGroupBox):
    def __init__(self, title_key='model_config'):
        super().__init__(tr(title_key))
        self._title_key = title_key
        self._form = QFormLayout()

        self.model_type = QComboBox()
        self.model_type.addItems(["FlexibleUNet", "UNet++"])
        self.model_type.currentTextChanged.connect(self._on_model_type_change)
        self._lbl_model_type = QLabel(tr('model_type'))
        self._form.addRow(self._lbl_model_type, self.model_type)

        self.block_type = QComboBox()
        self.block_type.addItems(["double_conv", "res_block"])
        self._lbl_block = QLabel(tr('block_type'))
        self._form.addRow(self._lbl_block, self.block_type)

        self.down_type = QComboBox()
        self.down_type.addItems(["maxpool", "strided_conv"])
        self._lbl_down = QLabel(tr('down_type'))
        self._form.addRow(self._lbl_down, self.down_type)

        self.up_type = QComboBox()
        self.up_type.addItems(["conv_transpose", "bilinear"])
        self._lbl_up = QLabel(tr('up_type'))
        self._form.addRow(self._lbl_up, self.up_type)

        self.skip_type = QComboBox()
        self.skip_type.addItems(["cat", "add", "attention", "se"])
        self._lbl_skip = QLabel(tr('skip_type'))
        self._form.addRow(self._lbl_skip, self.skip_type)

        self.bottleneck_type = QComboBox()
        self.bottleneck_type.addItems(["double_conv", "res_block", "atrous"])
        self._lbl_bneck = QLabel(tr('bottleneck_type'))
        self._form.addRow(self._lbl_bneck, self.bottleneck_type)

        self.depth = QSpinBox()
        self.depth.setRange(3, 5)
        self.depth.setValue(4)
        self._lbl_depth = QLabel(tr('depth_label'))
        self._form.addRow(self._lbl_depth, self.depth)

        self.deep_supervision = QCheckBox("Deep Supervision")
        self._form.addRow("", self.deep_supervision)

        self._flexible_widgets = [
            self.block_type, self.down_type, self.up_type,
            self.skip_type, self.bottleneck_type,
        ]

        self.setLayout(self._form)
        self._on_model_type_change(self.model_type.currentText())

    def retranslate(self):
        self.setTitle(tr(self._title_key))
        self._lbl_model_type.setText(tr('model_type'))
        self._lbl_block.setText(tr('block_type'))
        self._lbl_down.setText(tr('down_type'))
        self._lbl_up.setText(tr('up_type'))
        self._lbl_skip.setText(tr('skip_type'))
        self._lbl_bneck.setText(tr('bottleneck_type'))
        self._lbl_depth.setText(tr('depth_label'))

    def _on_model_type_change(self, text):
        is_flex = text == "FlexibleUNet"
        for w in self._flexible_widgets:
            w.setEnabled(is_flex)
        self.deep_supervision.setEnabled(not is_flex)

    def build_model(self, in_channels=3, num_classes=2):
        if self.model_type.currentText() == "FlexibleUNet":
            return FlexibleUNet(
                in_channels=in_channels, num_classes=num_classes,
                depth=self.depth.value(),
                block_type=self.block_type.currentText(),
                down_type=self.down_type.currentText(),
                up_type=self.up_type.currentText(),
                skip_type=self.skip_type.currentText(),
                bottleneck_type=self.bottleneck_type.currentText(),
            )
        else:
            return UNetPlusPlus(
                in_channels=in_channels, num_classes=num_classes,
                depth=self.depth.value(),
                deep_supervision=self.deep_supervision.isChecked(),
            )

    def config_name(self):
        if self.model_type.currentText() == "FlexibleUNet":
            return (f"Flex_d{self.depth.value()}"
                    f"_{self.block_type.currentText()}"
                    f"_{self.down_type.currentText()}"
                    f"_{self.up_type.currentText()}"
                    f"_{self.skip_type.currentText()}"
                    f"_{self.bottleneck_type.currentText()}")
        else:
            ds = "_ds" if self.deep_supervision.isChecked() else ""
            return f"UNetPP_d{self.depth.value()}{ds}"

    def config_dict(self):
        if self.model_type.currentText() == "FlexibleUNet":
            return {
                'type': 'FlexibleUNet',
                'block': self.block_type.currentText(),
                'down': self.down_type.currentText(),
                'up': self.up_type.currentText(),
                'skip': self.skip_type.currentText(),
                'bottleneck': self.bottleneck_type.currentText(),
                'depth': self.depth.value(),
            }
        else:
            return {
                'type': 'UNet++',
                'depth': self.depth.value(),
                'deep_sup': self.deep_supervision.isChecked(),
            }


# ══════════════════════════ Tab 1: 配置 ══════════════════════════

class ConfigTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout()

        self.config_panel = ModelConfigPanel('model_config')
        layout.addWidget(self.config_panel)

        btn_layout = QHBoxLayout()
        self.test_btn = QPushButton(tr('test_forward'))
        self.test_btn.clicked.connect(self.test_forward)
        btn_layout.addWidget(self.test_btn)
        layout.addLayout(btn_layout)

        self.info_label = QTextEdit()
        self.info_label.setReadOnly(True)
        self.info_label.setMaximumHeight(200)
        layout.addWidget(self.info_label)

        layout.addStretch()
        self.setLayout(layout)

    def retranslate(self):
        self.config_panel.retranslate()
        self.test_btn.setText(tr('test_forward'))

    def test_forward(self):
        try:
            model = self.config_panel.build_model()
            dummy = torch.randn(1, 3, 256, 256)
            out = model(dummy)
            params = count_params(model)
            if isinstance(out, list):
                shape_str = str([str(o.shape) for o in out])
            else:
                shape_str = str(out.shape)
            self.info_label.setText(
                f"{tr('model_label')}: {self.config_panel.config_name()}\n"
                f"{tr('params_label')}: {params:,}\n"
                f"{tr('input_label')}: torch.Size([1, 3, 256, 256])\n"
                f"{tr('output_label')}: {shape_str}\n"
                f"{tr('forward_pass_ok')} ✓"
            )
        except Exception:
            self.info_label.setText(f"{tr('error_label')}:\n{traceback.format_exc()}")


# ══════════════════════════ Tab 2: 训练 ══════════════════════════

class TrainTab(QWidget):
    def __init__(self):
        super().__init__()
        self.worker = None

        main_layout = QVBoxLayout()

        top_splitter = QSplitter(Qt.Horizontal)

        self.config_panel = ModelConfigPanel('model_config')
        top_splitter.addWidget(self.config_panel)

        self.train_group = QGroupBox(tr('train_params'))
        train_form = QFormLayout()

        self.data_dir_label = QLabel("test_100")
        self.data_dir_btn = QPushButton(tr('select_data_dir'))
        self.data_dir_btn.clicked.connect(self._select_data_dir)
        data_row = QHBoxLayout()
        data_row.addWidget(self.data_dir_label)
        data_row.addWidget(self.data_dir_btn)
        self._lbl_data_dir = QLabel(tr('data_dir'))
        train_form.addRow(self._lbl_data_dir, data_row)

        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 500)
        self.epochs_spin.setValue(25)
        train_form.addRow("Epochs:", self.epochs_spin)

        self.bs_spin = QSpinBox()
        self.bs_spin.setRange(1, 64)
        self.bs_spin.setValue(8)
        train_form.addRow("Batch Size:", self.bs_spin)

        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setDecimals(6)
        self.lr_spin.setRange(0.000001, 1.0)
        self.lr_spin.setValue(0.0001)
        self.lr_spin.setSingleStep(0.0001)
        train_form.addRow("Learning Rate:", self.lr_spin)

        self.img_size_spin = QSpinBox()
        self.img_size_spin.setRange(64, 1024)
        self.img_size_spin.setSingleStep(32)
        self.img_size_spin.setValue(256)
        train_form.addRow("Image Size:", self.img_size_spin)

        self.train_ratio_spin = QDoubleSpinBox()
        self.train_ratio_spin.setRange(0.1, 0.99)
        self.train_ratio_spin.setValue(0.8)
        self.train_ratio_spin.setSingleStep(0.05)
        train_form.addRow("Train Ratio:", self.train_ratio_spin)

        self.train_group.setLayout(train_form)
        top_splitter.addWidget(self.train_group)

        main_layout.addWidget(top_splitter)

        btn_layout = QHBoxLayout()
        self.train_btn = QPushButton(tr('start_train'))
        self.train_btn.clicked.connect(self.start_training)
        btn_layout.addWidget(self.train_btn)

        self.stop_btn = QPushButton(tr('stop_train'))
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_training)
        btn_layout.addWidget(self.stop_btn)

        self.progress = QProgressBar()
        btn_layout.addWidget(self.progress)
        main_layout.addLayout(btn_layout)

        bottom_splitter = QSplitter(Qt.Horizontal)

        self.figure = Figure(figsize=(8, 3))
        self.canvas = FigureCanvas(self.figure)
        bottom_splitter.addWidget(self.canvas)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumWidth(350)
        bottom_splitter.addWidget(self.log_text)

        main_layout.addWidget(bottom_splitter)
        self.setLayout(main_layout)

        self.train_losses = []
        self.test_losses = []
        self.mious = []

    def retranslate(self):
        self.config_panel.retranslate()
        self.train_group.setTitle(tr('train_params'))
        self.data_dir_btn.setText(tr('select_data_dir'))
        self._lbl_data_dir.setText(tr('data_dir'))
        self.train_btn.setText(tr('start_train'))
        self.stop_btn.setText(tr('stop_train'))

    def _select_data_dir(self):
        d = QFileDialog.getExistingDirectory(self, tr('select_data_dir'))
        if d:
            self.data_dir_label.setText(d)

    def start_training(self):
        self.train_losses.clear()
        self.test_losses.clear()
        self.mious.clear()

        data_dir = self.data_dir_label.text()
        img_size = self.img_size_spin.value()
        bs = self.bs_spin.value()
        epochs = self.epochs_spin.value()
        lr = self.lr_spin.value()
        ratio = self.train_ratio_spin.value()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.log_text.clear()
        self.log(f"{tr('device_label')}: {device}")
        self.log(f"{tr('data_dir_log')}: {data_dir}")

        try:
            full_ds = PetSegDataset(data_dir, img_size=img_size)
            all_ids = full_ds.ids[:]
            random.seed(42)
            random.shuffle(all_ids)
            split = int(len(all_ids) * ratio)
            train_ids = all_ids[:split]
            test_ids = all_ids[split:]

            train_ds = PetSegDataset(data_dir, img_size=img_size, ids=train_ids)
            test_ds = PetSegDataset(data_dir, img_size=img_size, ids=test_ids)
            train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                                      num_workers=0, pin_memory=True)
            test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False,
                                     num_workers=0, pin_memory=True)
            self.log(f"{tr('train_count')}: {len(train_ds)}, {tr('test_count')}: {len(test_ds)}")

            model = self.config_panel.build_model()
            params = count_params(model)
            run_name = self.config_panel.config_name()
            self.log(f"{tr('model_label')}: {run_name}")
            self.log(f"{tr('params_label')}: {params:,}")

            self.worker = TrainWorker(
                model, train_loader, test_loader,
                len(train_ds), len(test_ds),
                epochs, lr, device, "checkpoints", run_name,
            )
            self.worker.epoch_done.connect(self._on_epoch_done)
            self.worker.finished_signal.connect(self._on_finished)

            self.progress.setMaximum(epochs)
            self.progress.setValue(0)
            self.train_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
            self.worker.start()

        except Exception as e:
            self.log(f"{tr('error_label')}: {e}")

    def stop_training(self):
        if self.worker:
            self.worker.stop()

    def _on_epoch_done(self, epoch, train_loss, test_loss, miou, lr):
        self.train_losses.append(train_loss)
        self.test_losses.append(test_loss)
        self.mious.append(miou)
        self.progress.setValue(epoch)
        self.log(f"Epoch {epoch}: TrLoss={train_loss:.4f} TeLoss={test_loss:.4f} "
                 f"mIoU={miou:.4f} LR={lr:.6f}")
        self._update_plot()

    def _on_finished(self, msg):
        self.log(msg)
        self.train_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

    def _update_plot(self):
        self.figure.clear()
        epochs = range(1, len(self.train_losses) + 1)

        ax1 = self.figure.add_subplot(121)
        ax1.plot(epochs, self.train_losses, 'b-', label='Train Loss')
        ax1.plot(epochs, self.test_losses, 'r-', label='Test Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Loss')
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)

        ax2 = self.figure.add_subplot(122)
        ax2.plot(epochs, self.mious, 'g-', label='mIoU')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('mIoU')
        ax2.set_title('mIoU')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)

        self.figure.tight_layout()
        self.canvas.draw()

    def log(self, msg):
        self.log_text.append(msg)


# ══════════════════════════ Tab 3: 预测 ══════════════════════════

class PredictTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout()

        top = QHBoxLayout()
        self.config_panel = ModelConfigPanel('model_config')
        top.addWidget(self.config_panel)

        self.right_group = QGroupBox(tr('predict_settings'))
        right_form = QFormLayout()

        self.weight_label = QLabel(tr('not_selected'))
        self.weight_btn = QPushButton(tr('select_weight'))
        self.weight_btn.clicked.connect(self._select_weight)
        w_row = QHBoxLayout()
        w_row.addWidget(self.weight_label)
        w_row.addWidget(self.weight_btn)
        self._lbl_weight = QLabel(tr('weight_file'))
        right_form.addRow(self._lbl_weight, w_row)

        self.pred_data_label = QLabel("test_100")
        self.pred_data_btn = QPushButton(tr('select_data_dir'))
        self.pred_data_btn.clicked.connect(self._select_data)
        d_row = QHBoxLayout()
        d_row.addWidget(self.pred_data_label)
        d_row.addWidget(self.pred_data_btn)
        self._lbl_data = QLabel(tr('data_label'))
        right_form.addRow(self._lbl_data, d_row)

        self.num_samples_spin = QSpinBox()
        self.num_samples_spin.setRange(1, 12)
        self.num_samples_spin.setValue(6)
        self._lbl_samples = QLabel(tr('num_samples'))
        right_form.addRow(self._lbl_samples, self.num_samples_spin)

        self.predict_btn = QPushButton(tr('run_predict'))
        self.predict_btn.clicked.connect(self.run_predict)
        right_form.addRow("", self.predict_btn)

        self.right_group.setLayout(right_form)
        top.addWidget(self.right_group)
        layout.addLayout(top)

        self.figure = Figure(figsize=(10, 8))
        self.canvas = FigureCanvas(self.figure)
        scroll = QScrollArea()
        scroll.setWidget(self.canvas)
        scroll.setWidgetResizable(True)
        layout.addWidget(scroll)

        self.setLayout(layout)

    def retranslate(self):
        self.config_panel.retranslate()
        self.right_group.setTitle(tr('predict_settings'))
        self.weight_btn.setText(tr('select_weight'))
        self._lbl_weight.setText(tr('weight_file'))
        self.pred_data_btn.setText(tr('select_data_dir'))
        self._lbl_data.setText(tr('data_label'))
        self._lbl_samples.setText(tr('num_samples'))
        self.predict_btn.setText(tr('run_predict'))
        # 更新"未选择"文本（仅在还没选文件时）
        if not os.path.exists(self.weight_label.text()):
            self.weight_label.setText(tr('not_selected'))

    def _select_weight(self):
        f, _ = QFileDialog.getOpenFileName(self, tr('select_weight'), "checkpoints", "*.pth")
        if f:
            self.weight_label.setText(f)

    def _select_data(self):
        d = QFileDialog.getExistingDirectory(self, tr('select_data_dir'))
        if d:
            self.pred_data_label.setText(d)

    def run_predict(self):
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = self.config_panel.build_model()
            weight_path = self.weight_label.text()
            if not os.path.exists(weight_path):
                QMessageBox.warning(self, tr('error_label'), tr('err_select_weight'))
                return
            model.load_state_dict(torch.load(weight_path, map_location=device))
            model.to(device)
            model.eval()

            data_dir = self.pred_data_label.text()
            n = self.num_samples_spin.value()
            dataset = PetSegDataset(data_dir, img_size=256)
            loader = DataLoader(dataset, batch_size=n, shuffle=True)
            imgs, masks = next(iter(loader))

            with torch.no_grad():
                outputs = model(imgs.to(device))
                if isinstance(outputs, list):
                    outputs = outputs[-1]
                preds = outputs.argmax(dim=1).cpu().numpy()

            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])

            self.figure.clear()
            for i in range(n):
                img = imgs[i].numpy().transpose(1, 2, 0)
                img = (img * std + mean).clip(0, 1)

                ax1 = self.figure.add_subplot(n, 3, i * 3 + 1)
                ax1.imshow(img)
                ax1.set_title("Image", fontsize=8)
                ax1.axis("off")

                ax2 = self.figure.add_subplot(n, 3, i * 3 + 2)
                ax2.imshow(masks[i].numpy(), cmap="gray")
                ax2.set_title("Ground Truth", fontsize=8)
                ax2.axis("off")

                ax3 = self.figure.add_subplot(n, 3, i * 3 + 3)
                ax3.imshow(preds[i], cmap="gray")
                ax3.set_title("Prediction", fontsize=8)
                ax3.axis("off")

            self.figure.tight_layout()
            self.canvas.setMinimumHeight(n * 200)
            self.canvas.draw()

        except Exception:
            QMessageBox.critical(self, tr('error_label'), traceback.format_exc())


# ══════════════════════════ Tab 4: 对比 ══════════════════════════

class CompareTab(QWidget):
    def __init__(self):
        super().__init__()
        self.workers = []
        self.run_data = {}

        layout = QVBoxLayout()

        top = QHBoxLayout()

        self.config_panel = ModelConfigPanel('add_config')
        top.addWidget(self.config_panel)

        self.ctrl_group = QGroupBox(tr('compare_ctrl'))
        ctrl_layout = QVBoxLayout()

        self.add_btn = QPushButton(tr('add_to_list'))
        self.add_btn.clicked.connect(self._add_config)
        ctrl_layout.addWidget(self.add_btn)

        self.config_list = QListWidget()
        self.config_list.setSelectionMode(QAbstractItemView.MultiSelection)
        self._lbl_list = QLabel(tr('experiment_list'))
        ctrl_layout.addWidget(self._lbl_list)
        ctrl_layout.addWidget(self.config_list)

        self.remove_btn = QPushButton(tr('remove_selected'))
        self.remove_btn.clicked.connect(self._remove_selected)
        ctrl_layout.addWidget(self.remove_btn)

        param_form = QFormLayout()
        self.cmp_data_label = QLabel("test_100")
        self.cmp_data_btn = QPushButton(tr('select'))
        self.cmp_data_btn.clicked.connect(self._select_data)
        d_row = QHBoxLayout()
        d_row.addWidget(self.cmp_data_label)
        d_row.addWidget(self.cmp_data_btn)
        self._lbl_cmp_data = QLabel(tr('data_label'))
        param_form.addRow(self._lbl_cmp_data, d_row)

        self.cmp_epochs = QSpinBox()
        self.cmp_epochs.setRange(1, 500)
        self.cmp_epochs.setValue(25)
        param_form.addRow("Epochs:", self.cmp_epochs)

        self.cmp_bs = QSpinBox()
        self.cmp_bs.setRange(1, 64)
        self.cmp_bs.setValue(8)
        param_form.addRow("Batch:", self.cmp_bs)

        self.cmp_lr = QDoubleSpinBox()
        self.cmp_lr.setDecimals(6)
        self.cmp_lr.setRange(0.000001, 1.0)
        self.cmp_lr.setValue(0.0001)
        self.cmp_lr.setSingleStep(0.0001)
        param_form.addRow("LR:", self.cmp_lr)

        ctrl_layout.addLayout(param_form)

        self.run_btn = QPushButton(tr('start_compare'))
        self.run_btn.clicked.connect(self.start_compare)
        ctrl_layout.addWidget(self.run_btn)

        self.stop_all_btn = QPushButton(tr('stop_all'))
        self.stop_all_btn.setEnabled(False)
        self.stop_all_btn.clicked.connect(self.stop_all)
        ctrl_layout.addWidget(self.stop_all_btn)

        self.ctrl_group.setLayout(ctrl_layout)
        top.addWidget(self.ctrl_group)
        layout.addLayout(top)

        bottom = QSplitter(Qt.Horizontal)

        self.figure = Figure(figsize=(9, 4))
        self.canvas = FigureCanvas(self.figure)
        bottom.addWidget(self.canvas)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumWidth(400)
        bottom.addWidget(self.log_text)

        layout.addWidget(bottom)
        self.setLayout(layout)

        self.configs = []

    def retranslate(self):
        self.config_panel.retranslate()
        self.ctrl_group.setTitle(tr('compare_ctrl'))
        self.add_btn.setText(tr('add_to_list'))
        self._lbl_list.setText(tr('experiment_list'))
        self.remove_btn.setText(tr('remove_selected'))
        self.cmp_data_btn.setText(tr('select'))
        self._lbl_cmp_data.setText(tr('data_label'))
        self.run_btn.setText(tr('start_compare'))
        self.stop_all_btn.setText(tr('stop_all'))

    def _select_data(self):
        d = QFileDialog.getExistingDirectory(self, tr('select_data_dir'))
        if d:
            self.cmp_data_label.setText(d)

    def _add_config(self):
        cfg = self.config_panel.config_dict()
        name = self.config_panel.config_name()
        self.configs.append((name, cfg))
        self.config_list.addItem(name)
        self.log(f"{tr('added')}: {name}")

    def _remove_selected(self):
        indices = sorted([self.config_list.row(item)
                          for item in self.config_list.selectedItems()],
                         reverse=True)
        for i in indices:
            self.config_list.takeItem(i)
            self.configs.pop(i)

    def _build_model_from_cfg(self, cfg):
        if cfg['type'] == 'FlexibleUNet':
            return FlexibleUNet(
                block_type=cfg['block'], down_type=cfg['down'],
                up_type=cfg['up'], skip_type=cfg['skip'],
                bottleneck_type=cfg['bottleneck'], depth=cfg['depth'],
            )
        else:
            return UNetPlusPlus(
                depth=cfg['depth'],
                deep_supervision=cfg.get('deep_sup', False),
            )

    def start_compare(self):
        if len(self.configs) < 2:
            QMessageBox.warning(self, tr('hint'), tr('need_2_configs'))
            return

        self.run_data.clear()
        self.workers.clear()
        self.log_text.clear()

        data_dir = self.cmp_data_label.text()
        bs = self.cmp_bs.value()
        epochs = self.cmp_epochs.value()
        lr = self.cmp_lr.value()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        try:
            full_ds = PetSegDataset(data_dir, img_size=256)
            all_ids = full_ds.ids[:]
            random.seed(42)
            random.shuffle(all_ids)
            split = int(len(all_ids) * 0.8)
            train_ids = all_ids[:split]
            test_ids = all_ids[split:]

            train_ds = PetSegDataset(data_dir, img_size=256, ids=train_ids)
            test_ds = PetSegDataset(data_dir, img_size=256, ids=test_ids)
            train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
            test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=0)

            self.log(f"{tr('dataset_split')}: {tr('train_count')} {len(train_ds)} / "
                     f"{tr('test_count')} {len(test_ds)}")
            self.log(f"{len(self.configs)} {tr('compare_n_models')}\n")

            self.total_runs = len(self.configs)
            self.current_run_idx = 0
            self._train_loader = train_loader
            self._test_loader = test_loader
            self._train_size = len(train_ds)
            self._test_size = len(test_ds)
            self._epochs = epochs
            self._lr = lr
            self._device = device

            self.run_btn.setEnabled(False)
            self.stop_all_btn.setEnabled(True)

            self._start_next_run()

        except Exception as e:
            self.log(f"{tr('error_label')}: {e}")

    def _start_next_run(self):
        if self.current_run_idx >= self.total_runs:
            self.log(f"\n{tr('all_compare_done')}")
            self.run_btn.setEnabled(True)
            self.stop_all_btn.setEnabled(False)
            return

        name, cfg = self.configs[self.current_run_idx]
        self.run_data[name] = {'train_loss': [], 'test_loss': [], 'miou': []}
        self.log(f"--- {tr('compare_start')}: {name} ---")

        model = self._build_model_from_cfg(cfg)
        params = count_params(model)
        self.log(f"{tr('params_label')}: {params:,}")

        worker = TrainWorker(
            model, self._train_loader, self._test_loader,
            self._train_size, self._test_size,
            self._epochs, self._lr, self._device, "checkpoints", name,
        )

        run_name = name
        worker.epoch_done.connect(
            lambda ep, trl, tel, miou, lr, n=run_name:
                self._on_cmp_epoch(n, ep, trl, tel, miou, lr))
        worker.finished_signal.connect(self._on_cmp_finished)

        self.workers.append(worker)
        worker.start()

    def _on_cmp_epoch(self, name, epoch, train_loss, test_loss, miou, lr):
        self.run_data[name]['train_loss'].append(train_loss)
        self.run_data[name]['test_loss'].append(test_loss)
        self.run_data[name]['miou'].append(miou)
        self.log(f"[{name}] Ep{epoch} TrL={train_loss:.4f} TeL={test_loss:.4f} mIoU={miou:.4f}")
        self._update_compare_plot()

    def _on_cmp_finished(self, msg):
        self.log(msg)
        self.current_run_idx += 1
        self._start_next_run()

    def stop_all(self):
        for w in self.workers:
            w.stop()
        self.log(tr('all_stopped'))
        self.run_btn.setEnabled(True)
        self.stop_all_btn.setEnabled(False)

    def _update_compare_plot(self):
        self.figure.clear()
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
                  '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']

        ax1 = self.figure.add_subplot(131)
        ax2 = self.figure.add_subplot(132)
        ax3 = self.figure.add_subplot(133)

        for i, (name, data) in enumerate(self.run_data.items()):
            c = colors[i % len(colors)]
            epochs = range(1, len(data['train_loss']) + 1)
            if not data['train_loss']:
                continue
            short = name[:20] + ".." if len(name) > 22 else name
            ax1.plot(epochs, data['train_loss'], color=c, label=short)
            ax2.plot(epochs, data['test_loss'], color=c, label=short)
            ax3.plot(epochs, data['miou'], color=c, label=short)

        ax1.set_title('Train Loss', fontsize=9)
        ax1.set_xlabel('Epoch', fontsize=8)
        ax1.legend(fontsize=6)
        ax1.grid(True, alpha=0.3)

        ax2.set_title('Test Loss', fontsize=9)
        ax2.set_xlabel('Epoch', fontsize=8)
        ax2.legend(fontsize=6)
        ax2.grid(True, alpha=0.3)

        ax3.set_title('mIoU', fontsize=9)
        ax3.set_xlabel('Epoch', fontsize=8)
        ax3.legend(fontsize=6)
        ax3.grid(True, alpha=0.3)

        self.figure.tight_layout()
        self.canvas.draw()

    def log(self, msg):
        self.log_text.append(msg)


# ══════════════════════════ 主窗口 ══════════════════════════

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(1100, 750)

        # 工具栏 — 语言切换
        toolbar = QToolBar()
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        toolbar.addWidget(QLabel(f"  {tr('lang_label')} "))
        self.lang_combo = QComboBox()
        self.lang_combo.addItems(["中文", "English"])
        self.lang_combo.setCurrentIndex(0)
        self.lang_combo.currentIndexChanged.connect(self._on_lang_change)
        toolbar.addWidget(self.lang_combo)

        # 标签页
        self.tabs = QTabWidget()
        self.tab_config = ConfigTab()
        self.tab_train = TrainTab()
        self.tab_predict = PredictTab()
        self.tab_compare = CompareTab()

        self.tabs.addTab(self.tab_config, tr('tab_config'))
        self.tabs.addTab(self.tab_train, tr('tab_train'))
        self.tabs.addTab(self.tab_predict, tr('tab_predict'))
        self.tabs.addTab(self.tab_compare, tr('tab_compare'))

        self.setCentralWidget(self.tabs)

        self._update_status()
        self._update_title()

    def _on_lang_change(self, index):
        lang = 'zh' if index == 0 else 'en'
        set_lang(lang)
        self.retranslate()

    def retranslate(self):
        self._update_title()
        self._update_status()

        self.tabs.setTabText(0, tr('tab_config'))
        self.tabs.setTabText(1, tr('tab_train'))
        self.tabs.setTabText(2, tr('tab_predict'))
        self.tabs.setTabText(3, tr('tab_compare'))

        self.tab_config.retranslate()
        self.tab_train.retranslate()
        self.tab_predict.retranslate()
        self.tab_compare.retranslate()

    def _update_title(self):
        self.setWindowTitle(tr('window_title'))

    def _update_status(self):
        device = "CUDA" if torch.cuda.is_available() else "CPU"
        self.statusBar().showMessage(
            f"{tr('status_device')}: {device}  |  PyTorch {torch.__version__}")


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    font = QFont()
    font.setPointSize(10)
    app.setFont(font)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
