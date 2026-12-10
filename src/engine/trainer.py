"""单设备训练/验证循环（阶段 3：单 epoch；阶段 4：fit + CSV 日志 + 最佳 checkpoint）。

职责边界（刻意不做，留待后续阶段）：
- 梯度裁剪、EMA、分布式训练
- 数据集逻辑：训练/验证函数只消费调用方传入的 DataLoader（可迭代对象，
  每项为 (images, targets) 张量对），不绑定 CIFAR-100、不依赖 src/data

约定：
- train_one_epoch 以 train() 模式运行整个 epoch，结束时模型保持 train 模式；
- validate_one_epoch 以 eval() 模式运行整个 epoch（no_grad，BN 用 running
  统计、不更新参数与 running 统计），结束时模型保持 eval 模式；
- criterion 为 callable(logits, targets) -> 标量损失（硬标签，如
  nn.CrossEntropyLoss）；软目标准则（Mixup）与 Top-1 统计不兼容，暂不支持；
- fit 的调度器约定：每个 epoch 在验证完成后 step()；ReduceLROnPlateau
  传入该 epoch 的 val_loss（其 step(metrics) 签名要求），其余调度器无参调用；
- fit 记录的 learning_rate 为**该 epoch 训练实际使用**的学习率
  （即本轮验证后调度器更新之前，param_groups[0] 的取值）；
- fit 的 log_path（可选，阶段 4.3）：路径由调用方指定，每个 epoch 结束后向
  CSV **追加**一行（表头仅在文件不存在/为空时写入一次，字段固定为
  CSV_FIELDS，不重写整份文件）；写入失败抛出带 epoch 与路径的 RuntimeError
  并终止训练；train_time / val_time 用 perf_counter 计时（秒）；
- fit 的 best_ckpt_path（可选，阶段 4.4）：以 **val_loss 最低**为唯一标准，
  每个 epoch 验证后若刷新最佳（严格更低，并列保留更早者）则保存
  {model_state_dict（参数+缓冲区，张量转 CPU）, epoch, best_val_loss}；
  未刷新不写文件；先写临时文件再 os.replace 原子替换（降低写入中断损坏
  风险）；父目录不存在自动创建；torch.load 默认 weights_only=True 可直接
  加载。**不含 optimizer/scheduler/RNG 状态，非断点续训快照**；写入失败
  抛出带 epoch 与路径的 RuntimeError（保留原始异常链）并终止训练；
- fit 的 last_ckpt_path / resume_from / patience（阶段 4.5）：每个 epoch
  末原子保存续训快照 last.pt（model/optimizer/scheduler 状态 + torch/
  python/numpy 三类 RNG 状态 + best_val_loss + 早停计数，与 best.pt 的
  "仅最佳时写"相反，每个 epoch 都重写）；resume_from 以 **epochs=总轮数**
  语义恢复续训（epoch 从快照+1 续号、CSV 追加续写）；patience 为 val_loss
  连续无改善早停（默认 None 不启用）。细节契约见 fit docstring；
- 无设备假设：仅用 tensor.to(device) 搬运，CPU / MPS 均可；
- 已知约束（docs/model-design.md §6）：train 模式下 BatchNorm 在空间 1x1
  处 batch=1 会抛异常，训练时请保证 batch >= 2；小批量存在 BN γ 预热
  失稳风险，边界由批量大小主导（见 tests/test_fit.py 稳定性测试节）。
"""

import csv
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Callable, Iterable, Optional, Union

import numpy as np
import torch

__all__ = ["train_one_epoch", "validate_one_epoch", "fit"]

# CSV 日志固定字段（表头稳定性承诺：新增字段只会在文件末尾追加新列的场景下
# 由调用方自行处理，本引擎写入的表头永远与此一致）
CSV_FIELDS = ("epoch", "train_loss", "train_top1", "val_loss", "val_top1",
              "learning_rate", "train_time", "val_time")


def _check_loader(loader: Iterable) -> None:
    if len(loader) == 0:
        raise ValueError("loader 为空（0 个 batch），无法统计 epoch 指标")


def train_one_epoch(
    model: torch.nn.Module,
    loader: Iterable,
    criterion: Callable,
    optimizer: torch.optim.Optimizer,
    device,
) -> dict:
    """单 epoch 训练：前向 -> 损失 -> 反向 -> 优化器更新。

    返回 {"loss": 样本加权平均损失, "top1": Top-1 正确率(0~1),
    "samples": 样本数, "batches": 批数}。
    """
    model.train()
    _check_loader(loader)

    total_loss = 0.0
    correct = 0
    total_samples = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total_samples += batch_size

    return {
        "loss": total_loss / total_samples,
        "top1": correct / total_samples,
        "samples": total_samples,
        "batches": len(loader),
    }


@torch.no_grad()
def validate_one_epoch(
    model: torch.nn.Module,
    loader: Iterable,
    criterion: Callable,
    device,
) -> dict:
    """单 epoch 验证：eval + no_grad 下统计损失与 Top-1 accuracy。

    返回 {"loss": 样本加权平均损失, "top1": Top-1 正确率(0~1),
    "samples": 样本数, "batches": 批数}。
    """
    model.eval()
    _check_loader(loader)

    total_loss = 0.0
    correct = 0
    total_samples = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        logits = model(images)
        loss = criterion(logits, targets)

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total_samples += batch_size

    return {
        "loss": total_loss / total_samples,
        "top1": correct / total_samples,
        "samples": total_samples,
        "batches": len(loader),
    }


def fit(
    model: torch.nn.Module,
    loader_train: Iterable,
    loader_val: Iterable,
    criterion: Callable,
    optimizer: torch.optim.Optimizer,
    device,
    epochs: int,
    scheduler: Optional[object] = None,
    log_path: Optional[Union[str, Path]] = None,
    best_ckpt_path: Optional[Union[str, Path]] = None,
    last_ckpt_path: Optional[Union[str, Path]] = None,
    resume_from: Optional[Union[str, Path]] = None,
    patience: Optional[int] = None,
) -> list:
    """多 epoch 训练入口：逐 epoch 调用 train_one_epoch + validate_one_epoch。

    每个 epoch：
    1. 记录当前学习率（本轮训练实际使用值）；
    2. train_one_epoch(...)（perf_counter 计时 → train_time）；
    3. validate_one_epoch(...)（独立计时 → val_time）；
    4. 若提供 best_ckpt_path：本轮 val_loss 严格低于历史最佳时保存最佳模型；
    5. 若提供 scheduler：验证完成后 step() —— ReduceLROnPlateau 传入该轮
       val_loss，其余调度器（StepLR/CosineAnnealingLR 等）无参调用；
    6. 若提供 log_path：向该 CSV 文件追加一行本 epoch 记录。

    log_path 约定（路径完全由调用方指定，引擎不写死任何位置）：
    - 文件不存在或为空时先写入表头（CSV_FIELDS，字段顺序固定），随后每
      epoch 追加一行——多次调用 fit 可续写同一文件，不会重写整份文件；
    - 写入失败（父目录不存在、权限不足等 OSError）时抛出 RuntimeError，
      错误信息含 epoch 与路径，训练终止（已写完的行保留在文件中）。

    best_ckpt_path 约定（路径完全由调用方指定，支持 str 与 pathlib.Path）：
    - 判定标准固定为 val_loss 最低；第一次验证完成即创建文件，此后仅在该
      epoch 的 val_loss **严格低于**历史最佳时才重写（并列不覆盖）；
    - 保存内容：{"model_state_dict": 参数+缓冲区（张量统一转 CPU）,
      "epoch": 最佳 epoch, "best_val_loss": 对应验证损失}；
      torch.load(path)（torch 2.8 默认 weights_only=True）可直接加载；
    - 临时文件 + os.replace 原子替换，写入中断不会损坏已有 checkpoint；
      父目录不存在自动创建（mkdir parents=True, exist_ok=True）；
    - 写入失败时抛出 RuntimeError（信息含 epoch 与路径，保留原始异常链），
      训练终止。**不保存 optimizer/scheduler/RNG 状态，非断点续训快照**
      （续训快照见 last_ckpt_path）。

    last_ckpt_path（可选，断点续训快照）：每个 epoch 末（日志写入之后）
    原子保存 last.pt：{"model_state_dict"（CPU）, "optimizer_state_dict",
    "scheduler_state_dict"（无调度器时为 None）, "rng"（torch / python
    random / numpy 三类随机状态）, "epoch", "best_val_loss",
    "epochs_since_improve"}；与 best_ckpt_path 不同，该文件**每个 epoch
    都重写**（始终反映最新状态）。写入失败抛带 epoch 与路径的 RuntimeError
    并终止训练。

    resume_from（可选，断点续训）：从 last.pt 恢复后继续训练。**epochs 为
    总目标轮数**（标准 PyTorch 语义，含快照已训练的轮数）：恢复模型/优化器/
    调度器/三类随机状态与 best_val_loss/早停计数，epoch 从快照值 +1 续号；
    log_path 以追加方式续写（epoch 连续）。快照与本次调用的调度器配置不一致
    （一方有一方无）抛 ValueError；快照 epoch ≥ epochs 时无事可做，返回
    空列表。注意：RNG 快照针对 CPU 全局生成器（torch.get_rng_state 等），
    MPS 设备侧生成器状态无公开 API 可快照；本引擎自身不消费随机数，数据
    加载/增强走调用方随机源（CPU 全局 RNG 时 CPU 可逐位续训复现）。

    patience（可选，早停）：val_loss **连续 patience 个 epoch 未刷新历史
    最佳**（严格更低）时提前终止（刷新即归零，首次验证视为刷新）。默认
    None 不启用；传入须为正整数。早停发生时该 epoch 的 CSV 行与 last.pt
    已正常写入后才终止，返回的 history 长度 < epochs（调用方据此判断）。

    返回 history：list[dict]，每项含 epoch(1 起)、train_loss、train_top1、
    val_loss、val_top1、learning_rate、train_time、val_time（后两者单位秒，
    仅计训练/验证循环本身，不含调度与日志写入）。**resume 时仅含续训的
    epoch**（此前轮次可由调用方从 log.csv 读取）。
    """
    if epochs <= 0:
        raise ValueError(f"epochs 必须为正整数，得到 {epochs}")
    if patience is not None and patience <= 0:
        raise ValueError(f"patience 必须为正整数或 None，得到 {patience}")

    start_epoch = 1
    best_val_loss = float("inf")
    epochs_since_improve = 0
    if resume_from is not None:
        start_epoch, best_val_loss, epochs_since_improve = _restore_resume_snapshot(
            resume_from, model, optimizer, scheduler)

    history = []
    for epoch in range(start_epoch, epochs + 1):
        lr_used = optimizer.param_groups[0]["lr"]

        t0 = time.perf_counter()
        train_stats = train_one_epoch(model, loader_train, criterion, optimizer, device)
        train_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        val_stats = validate_one_epoch(model, loader_val, criterion, device)
        val_time = time.perf_counter() - t0

        # 最佳模型判定：严格更低才刷新（并列时保留更早的最佳，不重写文件）；
        # 早停计数刷新时归零、未刷新 +1
        if val_stats["loss"] < best_val_loss:
            best_val_loss = val_stats["loss"]
            epochs_since_improve = 0
            if best_ckpt_path is not None:
                _save_best_checkpoint(best_ckpt_path, model, epoch, best_val_loss)
        else:
            epochs_since_improve += 1

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_stats["loss"])
            else:
                scheduler.step()

        record = {
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "train_top1": train_stats["top1"],
            "val_loss": val_stats["loss"],
            "val_top1": val_stats["top1"],
            "learning_rate": lr_used,
            "train_time": train_time,
            "val_time": val_time,
        }
        history.append(record)

        if log_path is not None:
            _append_csv_row(log_path, record, epoch)

        if last_ckpt_path is not None:
            _save_resume_snapshot(last_ckpt_path, model, optimizer, scheduler,
                                  epoch, best_val_loss, epochs_since_improve)

        # 早停：连续 patience 个 epoch 未刷新最佳则终止（本 epoch 的日志与
        # 快照均已写入；调用方据 len(history) < epochs 判断发生早停）
        if patience is not None and epochs_since_improve >= patience:
            break

    return history


def _append_csv_row(log_path: Union[str, Path], record: dict, epoch: int) -> None:
    """向 CSV 追加一行 epoch 记录；文件不存在或为空时先写表头（只写一次）。

    写入失败时抛出带 epoch 与路径的 RuntimeError（保留原始 OSError 链）。
    """
    path = Path(log_path)
    try:
        new_file = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(CSV_FIELDS)
            writer.writerow([record[k] for k in CSV_FIELDS])
    except OSError as exc:
        raise RuntimeError(
            f"训练日志写入失败（epoch={epoch}，路径：{path}）：{exc}") from exc


def _save_best_checkpoint(
    ckpt_path: Union[str, Path],
    model: torch.nn.Module,
    epoch: int,
    best_val_loss: float,
) -> None:
    """原子保存最佳 checkpoint（仅模型权重，非续训快照，见 _save_resume_snapshot）。"""
    payload = {
        # 张量统一转 CPU，保证 CPU/MPS 训练产出的 checkpoint 均可
        # 在任意设备 map_location 加载；state_dict 含参数与缓冲区
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "epoch": epoch,
        "best_val_loss": best_val_loss,
    }
    _atomic_torch_save(ckpt_path, payload, "最佳 checkpoint 写入失败", epoch)


def _capture_rng() -> dict:
    """三类全局 RNG 状态快照（torch / python random / numpy）。

    NumPy state 内的 624×uint32 ndarray 转为 int 列表——weights_only=True
    的 torch.load 默认拒绝 numpy.core.multiarray._reconstruct 反序列化，
    纯 int 列表可直接加载，不放开任何反序列化面；恢复时重建数组。
    """
    state = np.random.get_state()
    return {
        "torch": torch.get_rng_state(),
        "python": random.getstate(),
        "numpy": (str(state[0]), [int(x) for x in state[1]], int(state[2]),
                  int(state[3]), float(state[4])),
    }


def _restore_rng(rng: dict) -> None:
    np_state = rng["numpy"]
    np.random.set_state((np_state[0], np.asarray(np_state[1], dtype=np.uint32),
                         np_state[2], np_state[3], np_state[4]))
    random.setstate(rng["python"])
    torch.set_rng_state(rng["torch"])


def _save_resume_snapshot(
    ckpt_path: Union[str, Path],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[object],
    epoch: int,
    best_val_loss: float,
    epochs_since_improve: int,
) -> None:
    """原子保存断点续训快照（每个 epoch 末调用，始终反映最新状态）。

    含 model/optimizer/scheduler 状态与三类 RNG 状态（torch/python/numpy），
    外加 best_val_loss 与早停计数——续训即可无缝衔接最佳判定与早停节奏。
    optimizer 状态张量按原设备保存：load_state_dict 会将其 cast 到对应参数
    的设备/dtype，故 CPU 快照可直接续训到任意设备。
    """
    payload = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "rng": _capture_rng(),
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "epochs_since_improve": epochs_since_improve,
    }
    _atomic_torch_save(ckpt_path, payload, "断点快照写入失败", epoch)


def _restore_resume_snapshot(
    resume_path: Union[str, Path],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[object],
) -> tuple:
    """从续训快照恢复全部状态，返回 (start_epoch, best_val_loss, epochs_since_improve)。

    快照与本次调用的调度器配置不一致（一方有一方无）时抛 ValueError。
    """
    snap = torch.load(Path(resume_path), map_location="cpu")
    snap_has_sched = snap["scheduler_state_dict"] is not None
    if snap_has_sched != (scheduler is not None):
        raise ValueError(
            f"调度器配置与快照不一致，无法续训：{resume_path}"
            f"（快照{'含' if snap_has_sched else '不含'}调度器状态，"
            f"本次调用{'传了' if scheduler is not None else '未传'} scheduler）")
    model.load_state_dict(snap["model_state_dict"])
    optimizer.load_state_dict(snap["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(snap["scheduler_state_dict"])
    _restore_rng(snap["rng"])
    return snap["epoch"] + 1, snap["best_val_loss"], snap["epochs_since_improve"]


def _atomic_torch_save(
    ckpt_path: Union[str, Path],
    payload: dict,
    error_prefix: str,
    epoch: int,
) -> None:
    """原子保存（临时文件 + os.replace，降低写入中断损坏风险）。

    父目录不存在自动创建；任何写入/序列化失败都会清理临时文件并抛出
    带 epoch 与路径的 RuntimeError（保留原始异常链）。
    """
    path = Path(ckpt_path)
    tmp_path = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "wb") as f:
            torch.save(payload, f)
        os.replace(tmp_path, path)
        tmp_path = None  # 已成功替换，无需清理
    except Exception as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"{error_prefix}（epoch={epoch}，路径：{path}）：{exc}") from exc
