"""阶段 4.3 验收测试：fit() 逐 epoch CSV 训练日志。

覆盖：
- 多 epoch 后行数 = 1（表头）+ epoch 数，epoch 列正确；
- 表头字段完整且顺序稳定（epoch / train_loss / train_top1 / val_loss /
  val_top1 / learning_rate / train_time / val_time）；
- CSV 中 learning_rate 与 fit() 返回的 history 逐项一致；
- CSV 可用 csv 模块重新读取，数值列均可 float() 解析且有限，
  train_time / val_time 有限且非负（与验证时间分开计时）；
- 同一路径连续两次 fit：追加续写且表头只出现一次（不重写整份文件）；
- 日志写入失败（父目录不存在）时抛出带 epoch 与路径的清晰错误。

随机 TensorDataset 数据，不下载 CIFAR-100，不依赖队友模块。
"""

import csv
import math

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.engine import fit
from src.models import build_model

NUM_CLASSES = 100

# 表头契约在本测试文件内独立声明（而非 import 引擎常量），
# 以锁定"字段名与顺序对外稳定"这一承诺本身。
EXPECTED_FIELDS = ["epoch", "train_loss", "train_top1", "val_loss", "val_top1",
                   "learning_rate", "train_time", "val_time"]


def _random_loader(num_samples=8, batch_size=4, size=64, num_classes=NUM_CLASSES, seed=0):
    g = torch.Generator().manual_seed(seed)
    images = torch.randn(num_samples, 3, size, size, generator=g)
    targets = torch.randint(0, num_classes, (num_samples,), generator=g)
    return DataLoader(TensorDataset(images, targets), batch_size=batch_size, shuffle=False)


def _run_fit(tmp_path, epochs=3, log_name="history.csv", seed=0):
    model = build_model("efficientvim_m1", num_classes=NUM_CLASSES)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    log_path = tmp_path / log_name
    history = fit(model, _random_loader(seed=seed), _random_loader(seed=seed + 1),
                  nn.CrossEntropyLoss(), optimizer, torch.device("cpu"), epochs=epochs,
                  log_path=log_path)
    return history, log_path


def test_log_row_count_and_fields(tmp_path):
    history, log_path = _run_fit(tmp_path, epochs=3)
    rows = list(csv.reader(log_path.read_text(encoding="utf-8").splitlines()))
    assert len(rows) == 1 + len(history), "CSV 行数应为 表头 + 每 epoch 一行"
    assert rows[0] == EXPECTED_FIELDS, "表头字段或顺序不符合稳定契约"
    assert [int(r[0]) for r in rows[1:]] == [1, 2, 3]


def test_log_learning_rate_matches_history(tmp_path):
    history, log_path = _run_fit(tmp_path, epochs=3)
    with log_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    # float(str(float)) 在 Python 3 精确往返，可做强相等断言
    assert [float(r["learning_rate"]) for r in rows] == [h["learning_rate"] for h in history]


def test_log_csv_roundtrip_and_times(tmp_path):
    history, log_path = _run_fit(tmp_path, epochs=2)
    with log_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    for row, h in zip(rows, history):
        vals = {k: float(row[k]) for k in EXPECTED_FIELDS}  # 任一列不可解析则此处抛错
        assert vals["epoch"] == h["epoch"]
        for k in ("train_loss", "train_top1", "val_loss", "val_top1", "learning_rate"):
            assert vals[k] == pytest.approx(h[k]), f"{k} 与 history 不一致"
        assert math.isfinite(vals["train_loss"]) and math.isfinite(vals["val_loss"])
        # 训练/验证时间分开记录：有限、非负（计时含噪声，不断言具体值）
        assert math.isfinite(vals["train_time"]) and vals["train_time"] >= 0
        assert math.isfinite(vals["val_time"]) and vals["val_time"] >= 0
        # 返回的 history 同样携带计时字段（接口保持超集兼容）
        assert math.isfinite(h["train_time"]) and h["train_time"] >= 0
        assert math.isfinite(h["val_time"]) and h["val_time"] >= 0


def test_log_same_path_appends_with_single_header(tmp_path):
    _run_fit(tmp_path, epochs=2, seed=10)
    _, log_path = _run_fit(tmp_path, epochs=3, seed=20)  # 同一路径第二次 fit

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + 2 + 3, "两次 fit 应追加续写（2+3 行数据）"
    assert sum(1 for ln in lines if ln.startswith("epoch,")) == 1, "表头应只出现一次"
    assert [int(ln.split(",")[0]) for ln in lines[1:]] == [1, 2, 1, 2, 3]


def test_log_write_failure_raises_clear_error(tmp_path):
    bad_path = tmp_path / "no_such_dir" / "history.csv"
    model = build_model("efficientvim_m1", num_classes=NUM_CLASSES)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loaders = (_random_loader(seed=30), _random_loader(seed=31))

    with pytest.raises(RuntimeError, match="训练日志写入失败") as excinfo:
        fit(model, *loaders, nn.CrossEntropyLoss(), optimizer, torch.device("cpu"),
            epochs=2, log_path=bad_path)

    msg = str(excinfo.value)
    assert "epoch=1" in msg, f"错误信息应指明出错的 epoch: {msg}"
    assert str(bad_path) in msg, f"错误信息应包含日志路径: {msg}"
