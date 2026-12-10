"""阶段 4.5 验收测试：fit() 断点续训（last_ckpt_path/resume_from）+ 早停（patience）。

断点可复现性验证（核心）：同一确定性场景两条路径跑满 4 epoch——
路径 A：单次 fit(epochs=4)；路径 B：fit(epochs=2) 落 last.pt 后，换全新
模型（不同随机初始化）/优化器/调度器 + 打乱的全局 RNG，resume_from 续跑
epoch3-4。model/optimizer/scheduler/三类 RNG 若未全部正确恢复，两侧
epoch3-4 的 loss/lr 序列必然分叉。train loader shuffle=True 消费全局
torch RNG ⇒ RNG 恢复错误立即从 batch 顺序分叉暴露；StepLR 逐轮衰减
⇒ learning_rate 序列锁定调度器状态。

早停验证：脚本化 val_loss（沿用 test_checkpoint.py 的
is_grad_enabled 区分 train/val 模式）构造"先降→平台→再降"场景，
锁定计数归零/累加/终止时机与快照中的计数一致性。

CPU 上小 MLP + 随机 TensorDataset，不下载 CIFAR-100，不依赖队友模块。
"""

import random

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.engine import fit

NUM_CLASSES = 10


def _all_seeds(seed: int) -> None:
    """与 train_experiment.py 相同的三类种子（torch 覆盖 CPU 全局生成器）。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _mlp() -> nn.Module:
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 8 * 8, 32),
        nn.ReLU(),
        nn.Linear(32, NUM_CLASSES),
    )


def _loaders(shuffle_train: bool = True):
    g = torch.Generator().manual_seed(0)
    images = torch.randn(16, 3, 8, 8, generator=g)
    targets = torch.randint(0, NUM_CLASSES, (16,), generator=g)
    train = DataLoader(TensorDataset(images, targets), batch_size=4, shuffle=shuffle_train)
    val = DataLoader(TensorDataset(images, targets), batch_size=4, shuffle=False)
    return train, val


class ScriptedValLoss:
    """train 调用走真实 CE（参数真实更新）；val 调用按 epoch 返回脚本值。

    val_calls 按验证 batch 计数（每 epoch 固定 batches_per_epoch 个），
    script[i] 即第 i+1 个 epoch 的 val_loss；脚本耗尽后取末值。
    """

    def __init__(self, per_epoch_script, batches_per_epoch: int):
        self.script = per_epoch_script
        self.batches = batches_per_epoch
        self.val_calls = 0

    def __call__(self, logits, targets):
        if torch.is_grad_enabled():
            return F.cross_entropy(logits, targets)
        idx = min(self.val_calls // self.batches, len(self.script) - 1)
        self.val_calls += 1
        return torch.tensor(self.script[idx])


# ---------- 1. 快照字段完整 ----------

def test_last_snapshot_contains_required_fields(tmp_path):
    _all_seeds(0)
    model = _mlp()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    train, val = _loaders()
    last_path = tmp_path / "last.pt"

    fit(model, train, val, nn.CrossEntropyLoss(), optimizer, torch.device("cpu"),
        epochs=2, last_ckpt_path=last_path)

    assert last_path.exists()
    assert not list(tmp_path.glob("*.tmp")), "不应残留临时文件"
    snap = torch.load(last_path)  # torch 2.8 默认 weights_only=True 即可加载
    assert {"model_state_dict", "optimizer_state_dict", "scheduler_state_dict",
            "rng", "epoch", "best_val_loss", "epochs_since_improve"} <= set(snap)
    assert set(snap["rng"]) == {"torch", "python", "numpy"}
    assert snap["epoch"] == 2
    model.load_state_dict(snap["model_state_dict"])  # strict 加载即验证键完备
    assert len(snap["optimizer_state_dict"]["state"]) > 0, \
        "momentum SGD 首个 step 后应有动量缓冲（optimizer 状态非空才有续训意义）"
    assert snap["scheduler_state_dict"] is None, "未传 scheduler 时快照该字段为 None"


# ---------- 2. 断点续训可复现性（核心） ----------

def test_resume_reproduces_uninterrupted_run(tmp_path):
    def _sched(opt):
        return torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)

    # 路径 A：一次跑满 4 epoch（留快照仅为对齐生产用法）
    _all_seeds(0)
    modelA = _mlp()
    optA = torch.optim.SGD(modelA.parameters(), lr=0.1, momentum=0.9)
    trainA, valA = _loaders()
    histA = fit(modelA, trainA, valA, nn.CrossEntropyLoss(), optA,
                torch.device("cpu"), epochs=4, scheduler=_sched(optA),
                last_ckpt_path=tmp_path / "lastA.pt")

    # 路径 B：前 2 epoch 落快照（与 A 完全同种子同构）
    _all_seeds(0)
    modelB = _mlp()
    optB = torch.optim.SGD(modelB.parameters(), lr=0.1, momentum=0.9)
    trainB, valB = _loaders()
    fit(modelB, trainB, valB, nn.CrossEntropyLoss(), optB,
        torch.device("cpu"), epochs=2, scheduler=_sched(optB),
        last_ckpt_path=tmp_path / "last.pt")

    # 模拟中断重启：全新模型（不同初始化）/优化器/调度器 + 打乱的全局 RNG
    _all_seeds(123)
    modelC = _mlp()
    optC = torch.optim.SGD(modelC.parameters(), lr=0.1, momentum=0.9)
    trainC, valC = _loaders()
    histC = fit(modelC, trainC, valC, nn.CrossEntropyLoss(), optC,
                torch.device("cpu"), epochs=4, scheduler=_sched(optC),
                resume_from=tmp_path / "last.pt")

    assert [h["epoch"] for h in histC] == [3, 4], "续训应从快照 epoch+1 续号"
    # CPU 逐位一致：任一状态（模型/优化器/调度器/三类 RNG）恢复失败都会在这里分叉
    for fa, fc in zip(histA[2:], histC):
        for k in ("train_loss", "train_top1", "val_loss", "val_top1", "learning_rate"):
            assert fa[k] == fc[k], \
                f"epoch{fa['epoch']} 字段 {k} 与不间断运行不一致：" \
                f"{fa[k]} vs {fc[k]}"


# ---------- 3. CSV 追加续写 + epoch 连续 ----------

def test_resume_continues_csv_with_continuous_epochs(tmp_path):
    log = tmp_path / "log.csv"
    last_path = tmp_path / "last.pt"
    _all_seeds(1)
    model = _mlp()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    train, val = _loaders()
    fit(model, train, val, nn.CrossEntropyLoss(), optimizer, torch.device("cpu"),
        epochs=2, log_path=log, last_ckpt_path=last_path)
    fit(model, train, val, nn.CrossEntropyLoss(), optimizer, torch.device("cpu"),
        epochs=4, resume_from=last_path, log_path=log)

    lines = log.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0].startswith("epoch,"), "表头只应出现一次且在首行"
    assert len(lines) == 5, "表头 1 行 + epoch1-4 各一行（续训追加，不重写）"
    assert [ln.split(",")[0] for ln in lines[1:]] == ["1", "2", "3", "4"], \
        "续训后 epoch 编号必须连续"


# ---------- 4. 调度器配置不一致 ----------

def test_resume_scheduler_mismatch_raises(tmp_path):
    last_path = tmp_path / "last.pt"

    # 快照含调度器 → 续训时不传 scheduler 应报错
    _all_seeds(2)
    model = _mlp()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    train, val = _loaders()
    fit(model, train, val, nn.CrossEntropyLoss(), opt, torch.device("cpu"),
        epochs=1, scheduler=torch.optim.lr_scheduler.StepLR(opt, step_size=1),
        last_ckpt_path=last_path)
    with pytest.raises(ValueError, match="调度器"):
        fit(model, train, val, nn.CrossEntropyLoss(), opt, torch.device("cpu"),
            epochs=2, resume_from=last_path)

    # 快照不含调度器 → 续训时传 scheduler 应报错
    fit(model, train, val, nn.CrossEntropyLoss(), opt, torch.device("cpu"),
        epochs=1, last_ckpt_path=last_path)
    with pytest.raises(ValueError, match="调度器"):
        fit(model, train, val, nn.CrossEntropyLoss(), opt, torch.device("cpu"),
            epochs=2, resume_from=last_path,
            scheduler=torch.optim.lr_scheduler.StepLR(opt, step_size=1))


# ---------- 5. 快照已达标：无事可做 ----------

def test_resume_no_remaining_epochs_returns_empty(tmp_path):
    _all_seeds(3)
    model = _mlp()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    train, val = _loaders()
    last_path = tmp_path / "last.pt"
    fit(model, train, val, nn.CrossEntropyLoss(), optimizer, torch.device("cpu"),
        epochs=2, last_ckpt_path=last_path)
    history = fit(model, train, val, nn.CrossEntropyLoss(), optimizer,
                  torch.device("cpu"), epochs=2, resume_from=last_path)
    assert history == [], "快照 epoch ≥ 总目标轮数时应返回空列表"


# ---------- 6-9. 早停 ----------

def test_patience_stops_after_plateau(tmp_path):
    _all_seeds(4)
    model = _mlp()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    train, val = _loaders()
    last_path = tmp_path / "last.pt"
    criterion = ScriptedValLoss([3.0, 2.0, 2.1, 2.05], batches_per_epoch=len(val))
    history = fit(model, train, val, criterion, optimizer, torch.device("cpu"),
                  epochs=10, patience=2, last_ckpt_path=last_path)
    # ep2 刷新最佳（2.0）计数归零；ep3（2.1）/ep4（2.05）未刷新计数 1、2
    # → 达 patience=2 在 epoch4 终止（目标 10 轮）
    assert [h["epoch"] for h in history] == [1, 2, 3, 4]
    snap = torch.load(last_path)
    assert snap["epoch"] == 4 and snap["epochs_since_improve"] == 2, \
        "终止 epoch 的快照应已写入且早停计数一致"


def test_patience_resets_on_improvement(tmp_path):
    _all_seeds(5)
    model = _mlp()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    train, val = _loaders()
    # ep3 平台计数 1；ep4 刷新（1.8）归零；ep5/ep6 再计数 1、2 → epoch6 终止
    criterion = ScriptedValLoss([3.0, 2.0, 2.5, 1.8, 2.2, 2.3],
                                batches_per_epoch=len(val))
    history = fit(model, train, val, criterion, optimizer, torch.device("cpu"),
                  epochs=10, patience=2)
    assert [h["epoch"] for h in history] == [1, 2, 3, 4, 5, 6], \
        "中途刷新最佳必须重置计数，否则会在 epoch5 提前终止"


def test_patience_none_runs_all_epochs(tmp_path):
    _all_seeds(6)
    model = _mlp()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    train, val = _loaders()
    criterion = ScriptedValLoss([3.0, 2.5], batches_per_epoch=len(val))
    history = fit(model, train, val, criterion, optimizer, torch.device("cpu"),
                  epochs=5, patience=None)
    assert len(history) == 5, "不启用早停时应跑满全部 epoch"


def test_patience_must_be_positive(tmp_path):
    _all_seeds(7)
    model = _mlp()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    train, val = _loaders()
    with pytest.raises(ValueError, match="patience"):
        fit(model, train, val, nn.CrossEntropyLoss(), optimizer,
            torch.device("cpu"), epochs=2, patience=0)
