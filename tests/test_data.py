# -*- coding: utf-8 -*-
"""CIFAR-100 数据模块测试。

覆盖（指导书：至少测试数据划分、输出形状、指标）：
1. 分层划分逻辑：数量、互斥、每类比例、种子确定性；
2. 划分索引保存/加载/复用；
3. 三种 DataLoader：形状 [B,3,H,W]、标签范围 [0,99]、shuffle/drop_last 语义；
4. DataModule 摘要字段。

测试不下载真实 CIFAR-100（用同规模假数据集替换 torchvision.datasets.CIFAR100，
官方规模 50000/10000 保持校验有效）；真实数据管道由 scripts/verify_data_pipeline.py
单独验证（下载 160MB，手动触发）。
"""
import json
import os
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.data import (
    CIFAR100DataModule,
    build_transforms,
    get_or_create_split,
    load_split_indices,
    make_stratified_split,
    save_split_indices,
)
from src.data.cifar100 import (
    NUM_TEST_OFFICIAL,
    NUM_TRAIN_OFFICIAL,
    split_filename,
)


@pytest.fixture
def sandbox_tmp():
    """工作区内临时目录（用 os.mkdir 创建，兼容文件沙箱；测试结束清理）。

    说明：pytest 内置 tmp_path 依赖 tempfile.mkdtemp，在受限文件沙箱下不可用。
    """
    base = Path(__file__).resolve().parent / ".sandbox_tmp"
    os.makedirs(base, exist_ok=True)
    d = base / f"t{uuid.uuid4().hex[:8]}"
    os.mkdir(d)
    yield d
    shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------
# 假数据集：规模与官方一致（50000/10000），图片惰性生成，不下载不占内存
# ---------------------------------------------------------------------------

class FakeCIFAR100(Dataset):
    def __init__(self, root, train=True, download=False):
        self.train = train
        self.n = NUM_TRAIN_OFFICIAL if train else NUM_TEST_OFFICIAL
        self.targets = [i % 100 for i in range(self.n)]
        self.classes = [f"class_{i:03d}" for i in range(100)]

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        rng = np.random.default_rng(idx)
        # CIFAR-100 原生 32×32（评估管线不裁剪，图片尺寸须与真实数据一致）
        img = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
        return Image.fromarray(img), self.targets[idx]


@pytest.fixture
def fake_cifar(monkeypatch):
    """把 torchvision.datasets.CIFAR100 替换为假数据集，并统计调用次数。"""
    calls = {"count": 0}

    def factory(root, train=True, download=False):
        calls["count"] += 1
        return FakeCIFAR100(root=root, train=train, download=download)

    import torchvision.datasets as d

    monkeypatch.setattr(d, "CIFAR100", factory)
    return calls


# ---------------------------------------------------------------------------
# 划分逻辑
# ---------------------------------------------------------------------------

def test_stratified_split_sizes_and_disjoint():
    targets = np.repeat(np.arange(100), 500)  # 100 类 × 500 = 官方训练集规模
    train_idx, val_idx = make_stratified_split(targets, val_ratio=0.1, seed=42)
    assert len(train_idx) == 45000
    assert len(val_idx) == 5000
    assert len(np.intersect1d(train_idx, val_idx)) == 0
    assert len(np.union1d(train_idx, val_idx)) == 50000
    # 每类验证集恰好 500*0.1 = 50 个
    per_cls_val = np.bincount(targets[val_idx], minlength=100)
    assert np.all(per_cls_val == 50)


def test_stratified_split_deterministic():
    targets = np.repeat(np.arange(100), 500)
    a = make_stratified_split(targets, seed=42)
    b = make_stratified_split(targets, seed=42)
    c = make_stratified_split(targets, seed=2024)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[1], c[1])  # 不同种子 → 不同划分
    assert len(c[1]) == 5000  # 但数量一致


def test_stratified_split_every_class_has_val_sample():
    # 每类样本数很少时也要保证每类至少 1 个验证样本
    targets = np.arange(100)  # 每类 1 个
    train_idx, val_idx = make_stratified_split(targets, val_ratio=0.1, seed=7)
    assert len(val_idx) == 100 and len(train_idx) == 0


def test_stratified_split_invalid_input():
    with pytest.raises(ValueError):
        make_stratified_split([], val_ratio=0.1)
    with pytest.raises(ValueError):
        make_stratified_split([0, 1, 2], val_ratio=0.0)
    with pytest.raises(ValueError):
        make_stratified_split([0, 1, 2], val_ratio=1.0)


# ---------------------------------------------------------------------------
# 划分索引保存 / 加载 / 复用
# ---------------------------------------------------------------------------

def test_split_save_load_roundtrip(sandbox_tmp):
    payload = {
        "seed": 42,
        "val_ratio": 0.1,
        "train_indices": np.arange(10),
        "val_indices": np.arange(10, 15),
        "test_indices": np.arange(15, 20),
        "note": "单元测试",
    }
    path = save_split_indices(payload, sandbox_tmp / "splits" / "x.json")
    loaded = load_split_indices(path)
    assert loaded["seed"] == 42
    assert np.array_equal(loaded["train_indices"], np.arange(10))
    assert loaded["note"] == "单元测试"
    assert "split" in path.name or path.parent.name == "splits"


def test_get_or_create_split_reuse_and_recreate(sandbox_tmp, fake_cifar):
    data_root, split_dir = sandbox_tmp / "data", sandbox_tmp / "splits"
    p1 = get_or_create_split(data_root, split_dir, seed=42, download=False)
    assert fake_cifar["count"] == 2  # train + test 各一次
    assert p1["n_train"] == 45000 and p1["n_val"] == 5000 and p1["n_test"] == 10000
    assert Path(p1["split_path"]).exists()

    p2 = get_or_create_split(data_root, split_dir, seed=42, download=False)
    assert fake_cifar["count"] == 2  # 复用：不重新加载数据集
    assert np.array_equal(p1["val_indices"], p2["val_indices"])

    p3 = get_or_create_split(data_root, split_dir, seed=42, download=False,
                             force_recreate=True)
    assert fake_cifar["count"] == 4  # 强制重建
    assert np.array_equal(p1["val_indices"], p3["val_indices"])  # 同种子结果仍一致


def test_get_or_create_split_seed_mismatch(sandbox_tmp, fake_cifar):
    data_root, split_dir = sandbox_tmp / "data", sandbox_tmp / "splits"
    get_or_create_split(data_root, split_dir, seed=42, download=False)
    # 伪造一个"同名但参数不符"的划分文件 → 复用时应报错而不是静默采用
    bad_path = split_dir / split_filename(2024, 0.1)
    save_split_indices(
        {"seed": 999, "val_ratio": 0.1, "train_indices": [], "val_indices": [],
         "test_indices": []},
        bad_path,
    )
    with pytest.raises(ValueError):
        get_or_create_split(data_root, split_dir, seed=2024, download=False)


# ---------------------------------------------------------------------------
# 变换与 DataModule 三种 DataLoader
# ---------------------------------------------------------------------------

def test_build_transforms_shapes():
    tf_train = build_transforms(32, training=True)
    tf_eval = build_transforms(32, training=False)
    tf_64_train = build_transforms(64, training=True)
    img32 = Image.fromarray(np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8))
    img40 = Image.fromarray(np.random.randint(0, 256, (40, 40, 3), dtype=np.uint8))
    # CIFAR-100 原生 32×32：训练（crop+flip）与评估（无随机增强）都输出 32×32
    assert tuple(tf_train(img32).shape) == (3, 32, 32)
    assert tuple(tf_eval(img32).shape) == (3, 32, 32)
    # img_size=64：先 Resize 再 crop，输出 64×64
    assert tuple(tf_64_train(img40).shape) == (3, 64, 64)
    # 评估管线不做裁剪（按设计：评估无随机增强，尺寸由 Resize 决定）
    tf_64_eval = build_transforms(64, training=False)
    assert tuple(tf_64_eval(img40).shape) == (3, 64, 64)


def _make_dm(sandbox_tmp, fake_cifar, img_size=32, batch_size=8):
    dm = CIFAR100DataModule(
        data_root=sandbox_tmp / "data",
        split_dir=sandbox_tmp / "splits",
        img_size=img_size,
        batch_size=batch_size,
        num_workers=0,
        download=False,
    )
    dm.prepare()
    return dm


def test_datamodule_loaders_shapes_and_labels(sandbox_tmp, fake_cifar):
    dm = _make_dm(sandbox_tmp, fake_cifar, img_size=32, batch_size=8)
    for loader, expected_len in ((dm.train_loader(), 45000),
                                 (dm.val_loader(), 5000),
                                 (dm.test_loader(), 10000)):
        assert len(loader.dataset) == expected_len
        x, y = next(iter(loader))
        assert tuple(x.shape) == (8, 3, 32, 32), f"batch 形状错误: {x.shape}"
        assert x.dtype == torch.float32
        assert ((y >= 0) & (y < 100)).all(), "标签超出 [0,99]"
        assert (x.abs().mean() < 10).item()  # 归一化后的合理数值范围
    # 语义检查：train shuffle+drop_last；val/test 不打乱不丢尾
    tl = dm.train_loader()
    assert isinstance(tl.sampler, torch.utils.data.RandomSampler)
    assert tl.drop_last is True
    for loader in (dm.val_loader(), dm.test_loader()):
        assert isinstance(loader.sampler, torch.utils.data.SequentialSampler)
        assert loader.drop_last is False


def test_datamodule_img_size_64(sandbox_tmp, fake_cifar):
    dm = _make_dm(sandbox_tmp, fake_cifar, img_size=64, batch_size=4)
    x, y = next(iter(dm.train_loader()))
    assert tuple(x.shape) == (4, 3, 64, 64)


def test_datamodule_split_properties(sandbox_tmp, fake_cifar):
    dm = _make_dm(sandbox_tmp, fake_cifar)
    assert len(dm.train_indices) == 45000
    assert len(dm.val_indices) == 5000
    assert len(dm.test_indices) == 10000
    assert dm.num_classes == 100
    assert len(dm.class_names) == 100
    assert dm.split_path.endswith(split_filename(42, 0.1))
    s = dm.summary()
    for key in ("n_train", "n_val", "n_test", "img_size", "batch_size", "split_seed"):
        assert key in s
    assert s["n_train"] == 45000 and s["n_val"] == 5000 and s["n_test"] == 10000


def test_datamodule_train_and_val_disjoint(sandbox_tmp, fake_cifar):
    dm = _make_dm(sandbox_tmp, fake_cifar)
    assert len(np.intersect1d(dm.train_indices, dm.val_indices)) == 0
