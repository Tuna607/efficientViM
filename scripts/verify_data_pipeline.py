# -*- coding: utf-8 -*-
"""CIFAR-100 真实数据管道验证脚本（下载官方数据后检查划分与三种 DataLoader）。

用途：手动/CI 触发的一次性端到端验证，会下载 CIFAR-100（约 160MB，来源
https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz，torchvision 自动下载）。
单元测试（pytest tests/）使用假数据集、不下载；本脚本验证"真实数据 + 真实划分"。

用法（项目根目录下运行）：
    python scripts/verify_data_pipeline.py [--img-size 32] [--batch-size 128]
退出码：0 = 全部通过；1 = 失败。
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

from src.data import CIFAR100DataModule  # noqa: E402


def main() -> int:
    # Windows GBK 控制台兼容：print 非 ASCII 字符时不抛 UnicodeEncodeError
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--img-size", type=int, default=32, help="输入分辨率（全组未拍板，仅验证用）")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--data-root", type=str, default=str(PROJ / "data"))
    ap.add_argument("--split-dir", type=str, default=str(PROJ / "experiments" / "splits"))
    args = ap.parse_args()

    print(f"项目根目录: {PROJ}")
    print(f"数据目录: {args.data_root}（首次运行将下载 CIFAR-100，约 160MB）\n")

    t0 = time.time()
    dm = CIFAR100DataModule(
        data_root=args.data_root,
        split_dir=args.split_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=0,
        download=True,
    )
    dm.prepare()
    print(f"[1] 数据准备完成（含下载/复用），耗时 {time.time() - t0:.1f}s")

    s = dm.summary()
    print("\n[2] 划分摘要（与实验记录一致）:")
    for k in ("dataset", "split_seed", "val_ratio", "n_train", "n_val", "n_test",
              "num_classes", "img_size", "batch_size", "train_aug"):
        print(f"    {k:12s}: {s[k]}")
    print(f"    划分索引文件: {dm.split_path}")

    # 每类验证样本数（分层划分应每类 50）
    train_targets = np.asarray(dm._train_ds.dataset.targets, dtype=np.int64)
    per_cls_val = np.bincount(train_targets[dm.val_indices], minlength=100)
    assert set(per_cls_val.tolist()) == {50}, f"每类验证数异常: {sorted(set(per_cls_val))}"
    print(f"[3] 分层验证集: 每类 50 样本，共 {len(dm.val_indices)}（= 50000×10%）")
    print(f"    训练/验证索引无交集: {len(np.intersect1d(dm.train_indices, dm.val_indices)) == 0}")

    print("\n[4] 三种 DataLoader 首批形状与标签范围:")
    for name, loader in (("train", dm.train_loader()), ("val", dm.val_loader()),
                         ("test", dm.test_loader())):
        x, y = next(iter(loader))
        ok = (
            tuple(x.shape) == (args.batch_size, 3, args.img_size, args.img_size)
            and x.dtype == torch.float32
            and bool(((y >= 0) & (y < 100)).all())
        )
        print(f"    {name:5s}: x={tuple(x.shape)} {x.dtype}  y∈[{int(y.min())},{int(y.max())}]  "
              f"shuffle={'Random' if name == 'train' else 'Sequential'}  -> {'OK' if ok else 'FAIL'}")
        if not ok:
            return 1

    print(f"\n[5] 类别数: {dm.num_classes}, 类别名示例: {dm.class_names[:5]} ...")
    print("\n全部检查通过 ✓")
    return 0


if __name__ == "__main__":
    sys.exit(main())
