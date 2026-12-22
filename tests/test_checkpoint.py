"""阶段 4.4 验收测试：fit() 最佳模型 checkpoint（best_ckpt_path）。

确定性构造：脚本化 criterion——train 调用返回真实 CrossEntropy（参数真实
更新），validate 调用（validate_one_epoch 在 no_grad 下运行，可用
torch.is_grad_enabled() 区分）按脚本返回固定值 ⇒ val_loss 序列
3.0 → 2.0 → 2.5：epoch2 刷新最佳并保存，epoch3 更差不覆盖。
验证 loader 每次被迭代（= 每个 epoch 验证开始）时快照模型 state_dict，
并记录此刻 checkpoint 文件是否已存在，用于逐位核对"保存的确是最佳
epoch 的权重"与"第一次验证完成即创建文件"。

随机 TensorDataset 数据，不下载 CIFAR-100，不依赖队友模块。
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.engine import fit
from src.models import build_model

NUM_CLASSES = 100
EXPECTED_CKPT_KEYS = {"model_state_dict", "epoch", "best_val_loss"}


def _random_loader(num_samples=8, batch_size=4, size=64, num_classes=NUM_CLASSES, seed=0):
    g = torch.Generator().manual_seed(seed)
    images = torch.randn(num_samples, 3, size, size, generator=g)
    targets = torch.randint(0, num_classes, (num_samples,), generator=g)
    return DataLoader(TensorDataset(images, targets), batch_size=batch_size, shuffle=False)


class ScriptedValLoss:
    """train 调用走真实 CE（保证参数真实更新）；val 调用按 epoch 返回脚本值。

    val_calls 按验证 batch 计数；本文件 loader 固定 8 样本 batch4（每轮
    验证恰 2 个 batch），故 script[i] 即第 i+1 个 epoch 的 val_loss。
    """

    def __init__(self, per_epoch_script):
        self.script = per_epoch_script
        self.val_calls = 0

    def __call__(self, logits, targets):
        if torch.is_grad_enabled():  # train_one_epoch：真实损失，真实更新
            return F.cross_entropy(logits, targets)
        idx = min(self.val_calls // 2, len(self.script) - 1)
        self.val_calls += 1
        return torch.tensor(self.script[idx])


class SnapshotValLoader:
    """每次被迭代（每个 epoch 验证开始）时快照 model.state_dict()。

    快照时机 = 训练后、保存判定前；validate 本身不改参数与缓冲区
    （no_grad + eval，见 tests/test_engine.py），故快照即保存时的状态。
    可选 watch_path：记录每次迭代开始时该路径是否已存在。
    """

    def __init__(self, loader, model, watch_path=None):
        self._loader = loader
        self._model = model
        self._watch = watch_path
        self.snapshots = {}  # 迭代序号(1 起) -> state_dict 副本
        self.watched_exists = {}
        self._n = 0

    def __iter__(self):
        self._n += 1
        self.snapshots[self._n] = {
            k: v.detach().clone() for k, v in self._model.state_dict().items()}
        if self._watch is not None:
            self.watched_exists[self._n] = self._watch.exists()
        return iter(self._loader)

    def __len__(self):
        return len(self._loader)


def _run_scripted_fit(tmp_path, script=(3.0, 2.0, 2.5), epochs=3, ckpt_name="best.pt"):
    torch.manual_seed(0)
    model = build_model("efficientvim_m1", num_classes=NUM_CLASSES)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    ckpt_path = tmp_path / ckpt_name
    snap_val = SnapshotValLoader(_random_loader(seed=11), model, watch_path=ckpt_path)
    history = fit(model, _random_loader(seed=10), snap_val,
                  ScriptedValLoss(list(script)), optimizer, torch.device("cpu"),
                  epochs=epochs, best_ckpt_path=ckpt_path)
    return history, ckpt_path, snap_val, model


# ---------- 1. 首次保存与字段 ----------

def test_checkpoint_saved_with_agreed_fields(tmp_path):
    history, ckpt_path, _, model = _run_scripted_fit(tmp_path)
    assert ckpt_path.exists(), "刷新最佳后应保存 checkpoint"
    assert not list(tmp_path.glob("*.tmp")), "不应残留临时文件"

    loaded = torch.load(ckpt_path)  # torch 2.8 默认 weights_only=True 即可加载
    assert set(loaded.keys()) == EXPECTED_CKPT_KEYS
    assert loaded["best_val_loss"] == min(h["val_loss"] for h in history)
    assert loaded["epoch"] == [h["val_loss"] for h in history].index(min(
        h["val_loss"] for h in history)) + 1
    ref_keys = dict(model.state_dict()).keys()
    assert set(loaded["model_state_dict"].keys()) == set(ref_keys)


# ---------- 2. 最佳 epoch 正确（先降后升）----------

def test_best_epoch_is_lowest_val_loss_down_then_up(tmp_path):
    history, ckpt_path, snap_val, _ = _run_scripted_fit(tmp_path, script=(3.0, 2.0, 2.5))
    assert [h["val_loss"] for h in history] == pytest.approx([3.0, 2.0, 2.5])

    # 第一次验证完成即创建（epoch2 验证开始时文件已存在）
    assert snap_val.watched_exists[1] is False, "epoch1 验证开始前不应有文件"
    assert snap_val.watched_exists[2] is True, "epoch1 验证完成后应已创建 checkpoint"

    loaded = torch.load(ckpt_path)
    assert loaded["epoch"] == 2, "val_loss 先降后升时最佳应为 epoch2"
    assert loaded["best_val_loss"] == pytest.approx(2.0)


# ---------- 3. 未刷新最佳时不覆盖 ----------

def test_checkpoint_not_overwritten_when_not_improved(tmp_path):
    # epoch1 之后连续更差：最佳必须停留在 epoch1（若发生覆盖 epoch 会变大）
    _, ckpt_path, _, _ = _run_scripted_fit(tmp_path, script=(3.0, 3.5, 3.2))
    loaded = torch.load(ckpt_path)
    assert loaded["epoch"] == 1
    assert loaded["best_val_loss"] == pytest.approx(3.0)

    # 先降后升场景：epoch3 更差，checkpoint 仍停留在 epoch2
    _, ckpt_path2, _, _ = _run_scripted_fit(
        tmp_path, script=(3.0, 2.0, 2.5), ckpt_name="best2.pt")
    loaded2 = torch.load(ckpt_path2)
    assert loaded2["epoch"] == 2 and loaded2["best_val_loss"] == pytest.approx(2.0)


# ---------- 4. 恢复参数与输出一致性 ----------

def test_state_dict_restores_params_and_outputs(tmp_path):
    _, ckpt_path, snap_val, model_final = _run_scripted_fit(tmp_path)
    loaded = torch.load(ckpt_path)
    assert loaded["epoch"] == 2, "前提：最佳为 epoch2（脚本 3.0→2.0→2.5）"

    x = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(42))

    ref_model = build_model("efficientvim_m1", num_classes=NUM_CLASSES)
    ref_model.load_state_dict(snap_val.snapshots[2])  # 保存瞬间的逐位状态
    ref_model.eval()

    ckpt_model = build_model("efficientvim_m1", num_classes=NUM_CLASSES)
    ckpt_model.load_state_dict(loaded["model_state_dict"])  # strict 加载即验证键完备
    ckpt_model.eval()

    with torch.no_grad():
        y_ref = ref_model(x)
        y_ckpt = ckpt_model(x)
        y_final = model_final.eval()(x)
    assert torch.equal(y_ckpt, y_ref), "恢复模型输出应与保存时逐位一致"
    assert not torch.allclose(y_ckpt, y_final, atol=1e-6), \
        "checkpoint 不应是训练结束的最终状态（最佳 epoch2 ≠ 最终 epoch3）"


# ---------- 5. 无路径兼容 ----------

def test_no_ckpt_path_writes_nothing(tmp_path):
    torch.manual_seed(1)
    model = build_model("efficientvim_m1", num_classes=NUM_CLASSES)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    history = fit(model, _random_loader(seed=20), _random_loader(seed=21),
                  nn.CrossEntropyLoss(), optimizer, torch.device("cpu"), epochs=2)
    assert len(history) == 2
    assert all({"epoch", "train_loss", "train_top1", "val_loss", "val_top1",
                "learning_rate", "train_time", "val_time"} <= set(h) for h in history)
    assert list(tmp_path.iterdir()) == [], "不传 best_ckpt_path 不应产生任何文件"


# ---------- 6. 父目录自动创建 ----------

def test_parent_dirs_created(tmp_path):
    ckpt_path = tmp_path / "deep" / "nested" / "dir" / "best.pt"
    torch.manual_seed(2)
    model = build_model("efficientvim_m1", num_classes=NUM_CLASSES)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    fit(model, _random_loader(seed=30), _random_loader(seed=31),
        nn.CrossEntropyLoss(), optimizer, torch.device("cpu"), epochs=1,
        best_ckpt_path=ckpt_path)
    assert ckpt_path.exists()
    assert torch.load(ckpt_path)["epoch"] == 1


# ---------- 7. 保存失败：清晰错误 + 异常链 + 临时文件清理 ----------

def test_save_failure_wraps_error_with_epoch_and_path(tmp_path):
    blocker = tmp_path / "blocker"          # 父目录位置被一个文件占据
    blocker.write_text("not a directory")
    ckpt_path = blocker / "best.pt"

    torch.manual_seed(3)
    model = build_model("efficientvim_m1", num_classes=NUM_CLASSES)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    with pytest.raises(RuntimeError, match="最佳 checkpoint 写入失败") as excinfo:
        fit(model, _random_loader(seed=40), _random_loader(seed=41),
            nn.CrossEntropyLoss(), optimizer, torch.device("cpu"), epochs=2,
            best_ckpt_path=ckpt_path)

    msg = str(excinfo.value)
    assert "epoch=1" in msg, f"错误信息应指明出错的 epoch: {msg}"
    assert str(ckpt_path) in msg, f"错误信息应包含保存路径: {msg}"
    assert excinfo.value.__cause__ is not None, "应保留原始异常链"
    assert isinstance(excinfo.value.__cause__, OSError)


def test_failed_save_leaves_no_tmp_file(tmp_path, monkeypatch):
    def _boom(*args, **kwargs):
        raise RuntimeError("模拟磁盘写入失败")

    monkeypatch.setattr(torch, "save", _boom)
    ckpt_path = tmp_path / "best.pt"

    torch.manual_seed(4)
    model = build_model("efficientvim_m1", num_classes=NUM_CLASSES)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    with pytest.raises(RuntimeError, match="模拟磁盘写入失败"):
        fit(model, _random_loader(seed=50), _random_loader(seed=51),
            nn.CrossEntropyLoss(), optimizer, torch.device("cpu"), epochs=1,
            best_ckpt_path=ckpt_path)

    assert not list(tmp_path.glob("*.tmp")), "失败后不应残留临时文件"
    assert not ckpt_path.exists(), "失败后不应留下不完整的目标文件"
