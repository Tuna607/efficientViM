"""阶段 4（第一部分）验收测试：fit() 多 epoch 训练循环与学习率调度器。

分两节（要求：稳定性测试与普通功能测试分开，不以降低配置难度隐藏问题）：
- 功能测试：多 epoch 正常结束、每 epoch 都执行训练+验证、调度器正确更新、
  无调度器正常运行、ReduceLROnPlateau 正确调用、CPU/MPS 兼容；
- 稳定性测试：显式刻画官方模型 LayerScale 预热期 BN γ 失稳的边界
  （docs/model-design.md §6：极小批量下 γ 梯度噪声极大 → eval 前向溢出
  NaN，CPU/MPS 皆然，非引擎/设备缺陷；边界由批量大小主导而非 lr），
  锁定"已知失稳角落"与"已验证稳定角落"。

数据均为 TensorDataset 随机张量，不下载 CIFAR-100，不依赖队友模块。
"""

import math

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pytest

from src.engine import fit, train_one_epoch, validate_one_epoch
from src.models import build_model

MPS_AVAILABLE = torch.backends.mps.is_available()
NUM_CLASSES = 100
SEED = 0


def _random_loader(num_samples=8, batch_size=4, size=64, num_classes=NUM_CLASSES, seed=SEED):
    g = torch.Generator().manual_seed(seed)
    images = torch.randn(num_samples, 3, size, size, generator=g)
    targets = torch.randint(0, num_classes, (num_samples,), generator=g)
    return DataLoader(TensorDataset(images, targets), batch_size=batch_size, shuffle=False)


class CountingLoader:
    """包装 DataLoader：统计被迭代次数（验证 fit 每 epoch 都跑训练+验证）。"""

    def __init__(self, loader):
        self._loader = loader
        self.iterations = 0

    def __iter__(self):
        self.iterations += 1
        return iter(self._loader)

    def __len__(self):
        return len(self._loader)


RECORD_KEYS = {"epoch", "train_loss", "train_top1", "val_loss", "val_top1", "learning_rate"}


def _assert_record_shape(history, epochs):
    assert len(history) == epochs
    assert [h["epoch"] for h in history] == list(range(1, epochs + 1))
    for h in history:
        assert RECORD_KEYS <= set(h.keys()), f"记录缺字段: {RECORD_KEYS - set(h.keys())}"
        assert 0.0 <= h["train_top1"] <= 1.0
        assert 0.0 <= h["val_top1"] <= 1.0


# ============================================================
# 一、功能测试（稳定配置：8 样本 batch4，lr 合理）
# ============================================================

def test_fit_completes_and_runs_both_phases_per_epoch():
    model = build_model("efficientvim_m1", num_classes=NUM_CLASSES)
    train_loader = CountingLoader(_random_loader(seed=1))
    val_loader = CountingLoader(_random_loader(seed=2))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    history = fit(model, train_loader, val_loader, nn.CrossEntropyLoss(),
                  optimizer, torch.device("cpu"), epochs=3)

    _assert_record_shape(history, 3)
    # 每个 epoch 都执行了训练和验证（3 epoch → 各迭代 3 次）
    assert train_loader.iterations == 3, "训练 loader 未在每个 epoch 被迭代"
    assert val_loader.iterations == 3, "验证 loader 未在每个 epoch 被迭代"
    # 稳定配置下损失有限
    for h in history:
        assert math.isfinite(h["train_loss"]) and math.isfinite(h["val_loss"])


def test_fit_without_scheduler_keeps_lr_constant():
    model = build_model("efficientvim_m1", num_classes=NUM_CLASSES)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    history = fit(model, _random_loader(seed=3), _random_loader(seed=4),
                  nn.CrossEntropyLoss(), optimizer, torch.device("cpu"), epochs=2)
    _assert_record_shape(history, 2)
    assert all(h["learning_rate"] == 0.01 for h in history), \
        "无调度器时学习率应保持不变"
    assert optimizer.param_groups[0]["lr"] == 0.01


def test_fit_step_scheduler_updates_lr():
    """普通调度器：每 epoch 验证后无参 step()；记录值为该 epoch 实际使用的 lr。"""
    model = build_model("efficientvim_m1", num_classes=NUM_CLASSES)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)

    history = fit(model, _random_loader(seed=5), _random_loader(seed=6),
                  nn.CrossEntropyLoss(), optimizer, torch.device("cpu"), epochs=3,
                  scheduler=scheduler)

    # epoch1 用 0.1，验证后减半；epoch2 用 0.05……
    assert [h["learning_rate"] for h in history] == pytest.approx([0.1, 0.05, 0.025])
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0125)


def test_fit_reduce_lr_on_plateau_step_called_with_val_loss():
    """ReduceLROnPlateau：step(val_loss) 调用约定 + 停滞时确定性降 lr。

    确定性构造：threshold=1e9（abs，mode=min）⇒ 除 epoch1 建立基线外，
    任何 val_loss 都不可能被判定为"改善" ⇒ 从第 2 个 epoch 起验证后必然降 lr，
    断言结果与训练数值无关。
    """
    model = build_model("efficientvim_m1", num_classes=NUM_CLASSES)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    class RecordingPlateau(torch.optim.lr_scheduler.ReduceLROnPlateau):
        """记录 step() 收到的指标，验证调用约定。"""
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.seen = []

        def step(self, metrics, epoch=None):
            self.seen.append(metrics)
            super().step(metrics, epoch)

    plateau = RecordingPlateau(optimizer, mode="min", factor=0.5, patience=0,
                               threshold=1e9, threshold_mode="abs")
    history = fit(model, _random_loader(seed=7), _random_loader(seed=8),
                  nn.CrossEntropyLoss(), optimizer, torch.device("cpu"), epochs=3,
                  scheduler=plateau)

    # 调用约定：每 epoch 恰好一次 step，且传入该轮 val_loss
    assert len(plateau.seen) == 3
    assert plateau.seen == [h["val_loss"] for h in history], \
        "ReduceLROnPlateau.step 未收到对应 epoch 的 val_loss"

    # epoch1 建立基线；此后必然判定"无改善" ⇒ epoch2/3 验证后各降一次
    assert [h["learning_rate"] for h in history] == pytest.approx([0.01, 0.01, 0.005])
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0025)


@pytest.mark.skipif(not MPS_AVAILABLE, reason="本机无 MPS 后端")
def test_fit_mps_multi_epoch():
    device = torch.device("mps")
    model = build_model("efficientvim_m1", num_classes=NUM_CLASSES).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    history = fit(model, _random_loader(seed=9), _random_loader(seed=10),
                  nn.CrossEntropyLoss(), optimizer, device, epochs=2)
    _assert_record_shape(history, 2)
    for h in history:
        assert math.isfinite(h["train_loss"]) and math.isfinite(h["val_loss"])


# ============================================================
# 二、稳定性测试（与功能测试分开；固定种子 + 固定 torch 版本下确定性）
# ============================================================
# 背景（docs/model-design.md §6 / tests/test_engine.py 注释）：
# 官方模型 LayerScale 预热期 BN γ 梯度噪声极大（batch=2 单步 grad 可达
# 2.4e3 ~ 3.4e7），γ 被推大后 train/eval BN 统计失配 → eval 前向逐级放大
# 至 fp32 溢出 NaN。CPU 与 MPS 皆可复现，属模型初始化动力学现象，非引擎
# 缺陷。边界刻画（characterization sweep，torch 2.8.0 CPU）：
# - batch2 角落（4 样本）失稳**不由 lr 主导**：梯度噪声极大时任何非零 lr
#   （实测 1e-4 ~ 2e-2）都可能使个别种子大参数跳变 → eval 非有限；
# - 稳定轴是**批量大小**：8 样本 batch4 在同一 lr=0.02 下 8/8 种子全稳定。
# 此处显式锁定两个角落，防止未来"悄悄降低测试难度"掩盖该风险。

AGGRESSIVE_CONFIG = dict(num_samples=4, batch_size=2)  # 已知失稳角落


def _fit_corner(seed, lr, epochs=2):
    torch.manual_seed(seed)
    model = build_model("efficientvim_m1", num_classes=NUM_CLASSES)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    return fit(model, _random_loader(**AGGRESSIVE_CONFIG, seed=seed + 100),
               _random_loader(**AGGRESSIVE_CONFIG, seed=seed + 200),
               nn.CrossEntropyLoss(), optimizer, torch.device("cpu"), epochs=epochs)


def test_stability_aggressive_corner_documents_bn_gamma_explosion():
    """已知失稳角落（4 样本 batch2 lr=0.02）：fit 不得崩溃；非有限 val_loss
    必现（characterization sweep 实测 7/8 种子，torch 2.8.0 CPU）。"""
    nonfinite = 0
    for seed in range(8):
        history = _fit_corner(seed, lr=0.02)  # 不抛异常即通过本项
        if any(not math.isfinite(h["val_loss"]) for h in history):
            nonfinite += 1
    assert nonfinite >= 1, \
        "失稳角落未复现非有限 val_loss——若因实现变更而消失，请重新审视本测试的前提"


def test_stability_same_lr_larger_batch_is_stable():
    """已验证稳定角落：同一 lr=0.02、同种子方案，仅批量增至 8 样本 batch4
    ⇒ 全部损失有限（characterization sweep 实测 8/8 种子，torch 2.8.0 CPU）。

    为什么"调低 lr"不是出路：batch2 角落单步 grad.abs().max() 可达 3.4e7，
    任何非零 lr（实测低至 1e-4）都可能使个别种子出现大参数跳变 → eval
    非有限损失。可靠的稳定轴是批量大小，故本测试沿批量轴锁定边界。
    """
    stable_config = dict(num_samples=8, batch_size=4)
    for seed in range(8):
        torch.manual_seed(seed)
        model = build_model("efficientvim_m1", num_classes=NUM_CLASSES)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
        history = fit(model, _random_loader(**stable_config, seed=seed + 100),
                      _random_loader(**stable_config, seed=seed + 200),
                      nn.CrossEntropyLoss(), optimizer, torch.device("cpu"), epochs=2)
        for h in history:
            assert math.isfinite(h["train_loss"]) and math.isfinite(h["val_loss"]), \
                f"batch4/8样本 lr=0.02 在 seed={seed} 出现非有限损失（预期稳定角落）"
