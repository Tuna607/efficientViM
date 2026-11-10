"""阶段 3 验收测试：单 epoch 训练/验证（随机数据，不依赖数据集模块）。

覆盖（任务要求第 7 条）：
- 训练后参数确实发生更新；
- 验证阶段不更新参数与 buffer（eval + no_grad 保证）；
- loss / accuracy 输出合理（随机初始化 + 随机标签下 loss ≈ ln(num_classes)）；
- CPU 与 MPS 均可运行；引擎与具体模型/数据集解耦。
"""

import math

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pytest

from src.engine import train_one_epoch, validate_one_epoch
from src.models import build_model

MPS_AVAILABLE = torch.backends.mps.is_available()
NUM_CLASSES = 100


def _random_loader(num_samples=8, batch_size=4, size=64, num_classes=NUM_CLASSES, seed=0):
    """随机图像 + 随机标签的临时 DataLoader（TensorDataset，无下载、无依赖）。"""
    g = torch.Generator().manual_seed(seed)
    images = torch.randn(num_samples, 3, size, size, generator=g)
    targets = torch.randint(0, num_classes, (num_samples,), generator=g)
    return DataLoader(TensorDataset(images, targets), batch_size=batch_size, shuffle=False)


def _snapshot(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _changed_keys(before, after):
    return [k for k in before if not torch.equal(before[k], after[k])]


# ---------- 训练更新参数 ----------

def test_engine_train_updates_params():
    model = build_model("efficientvim_m1", num_classes=NUM_CLASSES)
    device = torch.device("cpu")
    loader = _random_loader()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

    before = _snapshot(model)
    stats = train_one_epoch(model, loader, criterion, optimizer, device)
    after = model.state_dict()

    assert math.isfinite(stats["loss"])
    assert stats["samples"] == 8 and stats["batches"] == 2
    assert model.training, "train_one_epoch 结束后应保持 train 模式"

    changed = _changed_keys(before, after)
    assert len(changed) > 0, "训练后没有任何参数变化"

    # 梯度保证会更新的代表性参数：卷积权重（stem/mixer/分类头）、LayerScale alpha、
    # 融合权重、BN 权重（γ 的梯度 = Σ δ·x_hat，不依赖 γ 自身取值）
    for key in (
        "patch_embed.conv.0.conv.weight",
        "stages.0.blocks.0.mixer.hz_proj.conv.weight",
        "stages.0.blocks.0.alpha",
        "weights",
        "heads.0.weight",
        "stages.0.blocks.0.dwconv1.norm.weight",
    ):
        assert key in changed, f"预期更新的参数未变化: {key}"

    # 官方实现事实（复现发现）：mixer.A 参数是"函数惰性"的 ——
    # HSMSSD 中 A = softmax(dt + A.view(1,-1,1))，A_param 沿 softmax 维是常数平移，
    # softmax 平移不变 ⇒ 前向无效、梯度数学上恒为零（autograd 数值残差 ~1e-9，
    # lr×grad 低于 fp32 分辨率，故参数永不更新）。一轮训练 301/307 张量更新，
    # 唯一不变的就是 6 个 mixer.A。此断言锁定该理解，防止误判为 bug。
    assert "stages.0.blocks.0.mixer.A" not in changed
    a_grad = model.stages[0].blocks[0].mixer.A.grad
    assert a_grad is not None and a_grad.abs().max() < 1e-7, \
        "mixer.A 梯度应仅为平移不变性的舍入残差（~1e-9）"


def test_engine_train_loss_reasonable():
    """随机初始化 + 随机标签：模型近恒等映射、logits 近零，单 epoch 平均损失应接近 ln(100)≈4.6。"""
    model = build_model("efficientvim_m1", num_classes=NUM_CLASSES)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    stats = train_one_epoch(
        model, _random_loader(), nn.CrossEntropyLoss(), optimizer, torch.device("cpu"))
    assert 3.5 < stats["loss"] < 5.5, f"初始阶段 loss 异常: {stats['loss']}"


# ---------- 验证不更新参数 ----------

def test_engine_validate_freezes_params():
    model = build_model("efficientvim_m1", num_classes=NUM_CLASSES)
    device = torch.device("cpu")

    before = _snapshot(model)
    stats = validate_one_epoch(model, _random_loader(seed=1), nn.CrossEntropyLoss(), device)
    after = model.state_dict()

    changed = _changed_keys(before, after)
    assert changed == [], f"验证阶段改变了 state_dict: {changed}"
    assert not model.training, "validate_one_epoch 结束后应保持 eval 模式"
    assert 0.0 <= stats["top1"] <= 1.0
    assert math.isfinite(stats["loss"])
    assert stats["samples"] == 8 and stats["batches"] == 2


# ---------- 指标合理性 ----------

def test_engine_validate_metrics_reasonable():
    """随机初始化 + 随机标签：验证损失接近 ln(100)，Top-1 应接近随机水平（~1%），远低于 0.5。"""
    model = build_model("efficientvim_m1", num_classes=NUM_CLASSES).eval()
    stats = validate_one_epoch(
        model, _random_loader(seed=2), nn.CrossEntropyLoss(), torch.device("cpu"))
    assert 4.0 < stats["loss"] < 5.2, f"随机初始化损失应接近 ln(100)=4.6，实际 {stats['loss']}"
    assert stats["top1"] <= 0.5, "随机数据 + 随机模型不应得到高准确率"

    # 训练后验证：损失应有限、top1 仍在合法范围
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    train_one_epoch(model, _random_loader(seed=3), nn.CrossEntropyLoss(), optimizer, torch.device("cpu"))
    stats2 = validate_one_epoch(model, _random_loader(seed=4), nn.CrossEntropyLoss(), torch.device("cpu"))
    assert math.isfinite(stats2["loss"])
    assert 0.0 <= stats2["top1"] <= 1.0


# ---------- 引擎与模型/数据解耦 ----------

def test_engine_model_agnostic():
    """torchvision 基线与不同 num_classes 均可直接使用（无 CIFAR-100 硬编码）。"""
    loader = _random_loader(num_samples=4, batch_size=2, num_classes=10)
    criterion = nn.CrossEntropyLoss()

    resnet = build_model("resnet18", num_classes=10)
    opt = torch.optim.SGD(resnet.parameters(), lr=0.01)
    stats = train_one_epoch(resnet, loader, criterion, opt, torch.device("cpu"))
    assert math.isfinite(stats["loss"]) and stats["samples"] == 4

    vstats = validate_one_epoch(resnet, loader, criterion, torch.device("cpu"))
    assert 0.0 <= vstats["top1"] <= 1.0


def test_engine_empty_loader_raises():
    model = build_model("efficientvim_m1", num_classes=NUM_CLASSES)
    empty = DataLoader(TensorDataset(torch.randn(0, 3, 64, 64), torch.randint(0, 100, (0,))))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    with pytest.raises(ValueError):
        train_one_epoch(model, empty, nn.CrossEntropyLoss(), optimizer, torch.device("cpu"))
    with pytest.raises(ValueError):
        validate_one_epoch(model, empty, nn.CrossEntropyLoss(), torch.device("cpu"))


# ---------- MPS ----------

@pytest.mark.skipif(not MPS_AVAILABLE, reason="本机无 MPS 后端")
def test_engine_mps_train_and_validate():
    # 配置说明：官方模型在 LayerScale 预热阶段对超小批量 + 大学习率不稳定
    # （BN γ 梯度噪声可将 γ 推大两个数量级，train/eval 统计失配可致 eval 前向溢出 NaN，
    # 实测 4 样本 batch2 lr=0.02 时 7/8 种子复现，CPU 与 MPS 皆然，非设备缺陷；
    # 8 样本 batch4 下 lr=0.001~0.02 全部 8/8 种子稳定，故本用例采用该配置）。
    device = torch.device("mps")
    model = build_model("efficientvim_m1", num_classes=NUM_CLASSES).to(device)
    loader = _random_loader(num_samples=8, batch_size=4)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02)

    before = _snapshot(model)
    tstats = train_one_epoch(model, loader, criterion, optimizer, device)
    torch.mps.synchronize()
    after = model.state_dict()
    assert len(_changed_keys(before, after)) > 0, "MPS 训练后参数未更新"
    assert math.isfinite(tstats["loss"])

    vstats = validate_one_epoch(model, loader, criterion, device)
    torch.mps.synchronize()
    assert 0.0 <= vstats["top1"] <= 1.0
    assert math.isfinite(vstats["loss"])
