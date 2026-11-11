# -*- coding: utf-8 -*-
"""CIFAR-100 数据模块。

职责（模块 B 第一部分）：
1. 数据集下载与加载：torchvision.datasets.CIFAR100，官方训练集/测试集。
2. 数据划分：从官方训练集中按固定随机种子**分层**划分 10% 验证集
   （每类 500 样本 → 验证 50 样本，总计 45000/5000/10000），划分索引保存为
   JSON 文件并支持复用，保证三种模型使用完全相同的 train/val/test。
3. 三种 DataLoader：train（shuffle、drop_last）/ val / test（不打乱、不丢尾）。
4. 预处理与增强：分辨率、增强开关均由配置传入；v1 默认增强为
   RandomCrop(4) + RandomHorizontalFlip，与全组确认后可扩展 mixup/cutmix。

统一接口约定（与 src/models、src/evaluation 一致）：
- 模型输入  [B, 3, H, W]，输出 [B, 100]。
- 本模块只决定数据流；H=W 的最终取值由全组实验配置统一决定（未拍板前默认 32）。

复现要点（指导书要求）：
- 划分只依赖官方训练集顺序（固定 tarball）+ seed，任何机器重跑结果一致；
- 官方测试集（10000 张）全程只用于最终评估，不参与划分与调参。

环境说明：本模块只依赖 torch / torchvision / numpy / PIL，兼容团队 Mac MPS
环境（torch 2.8.0 / torchvision 0.23.0）与本机 Windows CPU 开发环境（torch 2.14）。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# CIFAR-100 训练/测试划分统计（torchvision 官方数据）
NUM_TRAIN_OFFICIAL = 50000
NUM_TEST_OFFICIAL = 10000
NUM_CLASSES = 100

# 划分默认值：固定种子 + 10% 验证集（指导书：训练集再划 10% 验证）
DEFAULT_SPLIT_SEED = 42
DEFAULT_VAL_RATIO = 0.10

# 输入分辨率（⚠️ 未拍板：全组统一确认前不要单独修改实验配置；此处仅作模块默认值）
DEFAULT_IMG_SIZE = 32

# CIFAR-100 通道统计（在官方训练集上计算的经典值，与主流复现一致）
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)

# 项目根目录：src/data/cifar100.py -> 项目根
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# 数据与划分索引默认位置（data/ 已在 .gitignore；划分索引入库以锁定划分）
DEFAULT_DATA_ROOT = _PROJECT_ROOT / "data"
DEFAULT_SPLIT_DIR = _PROJECT_ROOT / "experiments" / "splits"

# 默认训练增强开关（v1；正式方案待全组确认）
DEFAULT_TRAIN_AUG = ("random_crop", "horizontal_flip")


# ---------------------------------------------------------------------------
# 划分：生成 / 保存 / 加载
# ---------------------------------------------------------------------------

def make_stratified_split(
    targets: Sequence[int],
    val_ratio: float = DEFAULT_VAL_RATIO,
    seed: int = DEFAULT_SPLIT_SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """按类别分层划分训练/验证索引（确定性的，同 seed 同结果）。

    参数
    ----
    targets : 每个样本的类别标签（官方训练集顺序）。
    val_ratio : 验证集比例（按类内样本数四舍五入，每类至少 1 个）。
    seed : 随机种子（固定后划分可复现）。

    返回
    ----
    (train_indices, val_indices) : 均为 numpy 数组；两者互斥且并集为全集。
    """
    targets = np.asarray(targets, dtype=np.int64)
    if targets.ndim != 1 or len(targets) == 0:
        raise ValueError(f"targets 必须是一维非空数组, 实际 shape={targets.shape}")
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio 必须在 (0,1) 内, 实际 {val_ratio}")

    rng = np.random.default_rng(seed)
    train_parts: List[np.ndarray] = []
    val_parts: List[np.ndarray] = []

    for cls in range(int(targets.min()), int(targets.max()) + 1):
        cls_idx = np.nonzero(targets == cls)[0]
        rng.shuffle(cls_idx)
        n_val = max(1, int(round(len(cls_idx) * val_ratio)))
        val_parts.append(cls_idx[:n_val])
        train_parts.append(cls_idx[n_val:])

    train_idx = np.concatenate(train_parts)
    val_idx = np.concatenate(val_parts)
    rng.shuffle(train_idx)  # 打乱按类拼接的顺序，避免加载顺序引入偏置
    rng.shuffle(val_idx)

    assert len(np.intersect1d(train_idx, val_idx)) == 0, "训练/验证索引存在交集"
    assert len(train_idx) + len(val_idx) == len(targets), "索引数量与总样本数不一致"
    return train_idx, val_idx


def split_filename(seed: int, val_ratio: float) -> str:
    """划分索引文件名：cifar100_split_seed{seed}_val{val%}.json"""
    return f"cifar100_split_seed{seed}_val{int(round(val_ratio * 100)):02d}.json"


def save_split_indices(
    payload: Dict,
    path: Union[str, Path],
    split_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """把划分索引保存为 JSON（numpy 数组自动转 list）。

    若 ``path`` 只是文件名（不含目录），则放入 ``split_dir``（默认 experiments/splits/）。
    返回实际写入的路径。
    """
    path = Path(path)
    if path.parent == Path(".") or not path.is_absolute():
        if split_dir is None:
            split_dir = DEFAULT_SPLIT_DIR
        path = Path(split_dir) / path.name
    path.parent.mkdir(parents=True, exist_ok=True)

    # 确保 JSON 可序列化（numpy 整数/数组 -> 内建类型）
    serializable = json.loads(json.dumps(payload, cls=_NumpyJSONEncoder))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)
    return path


def load_split_indices(path: Union[str, Path]) -> Dict:
    """加载已保存的划分索引 JSON。"""
    with open(Path(path), "r", encoding="utf-8") as f:
        payload = json.load(f)
    for key in ("train_indices", "val_indices", "test_indices"):
        if key in payload and payload[key] is not None:
            payload[key] = np.asarray(payload[key], dtype=np.int64)
    return payload


class _NumpyJSONEncoder(json.JSONEncoder):
    """把 numpy 标量/数组编码为 JSON（防 2026 年仍有人在纠结 int64 不可序列化）。"""

    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def get_or_create_split(
    data_root: Union[str, Path] = DEFAULT_DATA_ROOT,
    split_dir: Union[str, Path] = DEFAULT_SPLIT_DIR,
    seed: int = DEFAULT_SPLIT_SEED,
    val_ratio: float = DEFAULT_VAL_RATIO,
    download: bool = True,
    force_recreate: bool = False,
) -> Dict:
    """获取 CIFAR-100 划分索引：优先复用已保存的 JSON，否则生成并保存。

    返回 payload 字段：
    - seed / val_ratio / created_at / split_path
    - num_train_official / num_test_official / num_classes
    - train_indices / val_indices / test_indices（numpy int64 数组）
    - n_train / n_val / n_test（划分后的数量）

    复用策略：同名文件存在且 seed/val_ratio 一致则直接加载（不下载数据）；
    官方训练集顺序固定，重跑生成也会得到完全相同的结果。
    """
    split_path = Path(split_dir) / split_filename(seed, val_ratio)

    if split_path.exists() and not force_recreate:
        payload = load_split_indices(split_path)
        if payload.get("seed") != seed or abs(payload.get("val_ratio", -1) - val_ratio) > 1e-9:
            raise ValueError(
                f"划分文件 {split_path} 的参数与请求不符（文件 seed={payload.get('seed')}, "
                f"val_ratio={payload.get('val_ratio')}；请求 seed={seed}, val_ratio={val_ratio}）。"
                f"请改名文件或使用 force_recreate=True 重新生成。"
            )
        payload["split_path"] = str(split_path)
        return payload

    # 需要官方训练集标签做分层划分（必要时触发下载）
    train_ds = datasets.CIFAR100(root=str(data_root), train=True, download=download)
    test_ds = datasets.CIFAR100(root=str(data_root), train=False, download=download)
    targets = np.asarray(train_ds.targets, dtype=np.int64)

    train_idx, val_idx = make_stratified_split(targets, val_ratio=val_ratio, seed=seed)
    test_idx = np.arange(len(test_ds), dtype=np.int64)

    payload = {
        "dataset": "CIFAR-100",
        "seed": int(seed),
        "val_ratio": float(val_ratio),
        "split_strategy": "stratified_per_class_random",
        "num_train_official": int(len(targets)),
        "num_test_official": int(len(test_idx)),
        "num_classes": NUM_CLASSES,
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "train_indices": train_idx,
        "val_indices": val_idx,
        "test_indices": test_idx,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_split_indices(payload, split_path)
    payload["split_path"] = str(split_path)
    return payload


# ---------------------------------------------------------------------------
# 预处理 / 数据增强
# ---------------------------------------------------------------------------

def build_transforms(
    img_size: int = DEFAULT_IMG_SIZE,
    training: bool = True,
    mean: Sequence[float] = CIFAR100_MEAN,
    std: Sequence[float] = CIFAR100_STD,
    train_aug: Iterable[str] = DEFAULT_TRAIN_AUG,
) -> transforms.Compose:
    """构建图像变换。

    - 训练：Resize(仅 img_size != 32 时) + RandomCrop(padding=4) + RandomHorizontalFlip
      + ToTensor + Normalize；增强可通过 ``train_aug`` 关闭（用于消融/调试）。
    - 验证/测试：Resize(仅 img_size != 32 时) + ToTensor + Normalize（无随机增强）。
    """
    train_aug = tuple(train_aug)
    ops: List[object] = []
    if training:
        if img_size != 32:
            ops.append(transforms.Resize(img_size))
        if "random_crop" in train_aug:
            ops.append(transforms.RandomCrop(img_size, padding=4))
        if "horizontal_flip" in train_aug:
            ops.append(transforms.RandomHorizontalFlip())
    else:
        if img_size != 32:
            ops.append(transforms.Resize(img_size))
    ops += [transforms.ToTensor(), transforms.Normalize(mean=tuple(mean), std=tuple(std))]
    return transforms.Compose(ops)


def get_class_names(data_root: Union[str, Path] = DEFAULT_DATA_ROOT) -> List[str]:
    """CIFAR-100 细粒度 100 类类别名（按官方顺序）。"""
    meta = datasets.CIFAR100(root=str(data_root), train=True, download=False)
    return list(meta.classes)


# ---------------------------------------------------------------------------
# 带独立变换的 Subset（train/val 同源、变换不同）
# ---------------------------------------------------------------------------

class _TransformSubset(Subset):
    """Subset 子类：与父数据集共享图片，但使用自己的 transform。

    train/val 都来自官方训练集（数据同源），但训练集需要增强、验证集不能有
    随机增强——在 Subset 层面挂不同 transform 即可，无需复制数据。
    """

    def __init__(self, dataset, indices, transform: Optional[object] = None):
        super().__init__(dataset, indices)
        self.transform = transform

    def __getitem__(self, idx):
        image, target = super().__getitem__(idx)
        if self.transform is not None:
            image = self.transform(image)
        return image, target

    def __getitems__(self, indices):
        # torch >= 2.14 要求重写 __getitem__ 的 Subset 子类同步实现 __getitems__
        #（torch 2.8 无此检查，多实现此方法在其上无害）。
        return [self.__getitem__(idx) for idx in indices]


# ---------------------------------------------------------------------------
# DataModule：train / val / test 三种 DataLoader
# ---------------------------------------------------------------------------

class CIFAR100DataModule:
    """CIFAR-100 数据模块：统一提供 train/val/test 三种 DataLoader。

    用法::

        dm = CIFAR100DataModule(img_size=32, batch_size=128)
        dm.prepare()                      # 下载数据(如需) + 生成/复用划分索引
        for x, y in dm.train_loader():    # x: [B,3,32,32] float, y: [B] int64
            ...
        acc = evaluate_model(model, dm.val_loader(), device)

    划分与预处理约定（v1，全组共同确认前请勿私自改动最终方案）：
    - 官方训练/测试集；训练集分层划 10% 验证（seed=42）；
    - 增强：RandomCrop(4) + RandomHorizontalFlip（训练），验证/测试无随机增强；
    - img_size 默认 32（CIFAR-100 原生），支持任意方形输入（如 64）。
    """

    def __init__(
        self,
        data_root: Union[str, Path] = DEFAULT_DATA_ROOT,
        split_dir: Union[str, Path] = DEFAULT_SPLIT_DIR,
        seed: int = DEFAULT_SPLIT_SEED,
        val_ratio: float = DEFAULT_VAL_RATIO,
        img_size: int = DEFAULT_IMG_SIZE,
        batch_size: int = 128,
        num_workers: int = 0,
        download: bool = True,
        mean: Sequence[float] = CIFAR100_MEAN,
        std: Sequence[float] = CIFAR100_STD,
        train_aug: Iterable[str] = DEFAULT_TRAIN_AUG,
        pin_memory: Optional[bool] = None,
        force_recreate: bool = False,
    ):
        self.data_root = Path(data_root)
        self.split_dir = Path(split_dir)
        self.seed = int(seed)
        self.val_ratio = float(val_ratio)
        self.img_size = int(img_size)
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.download = download
        self.mean = tuple(mean)
        self.std = tuple(std)
        self.train_aug = tuple(train_aug)
        self.force_recreate = force_recreate
        # pin_memory 仅在 CUDA 上有收益；None 时自动判断（MPS/CPU 下为 False）
        self.pin_memory = (
            torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
        )

        self._split: Optional[Dict] = None
        self._train_ds = self._val_ds = self._test_ds = None

    # ------------------------------------------------------------------ 准备

    def prepare(self) -> "CIFAR100DataModule":
        """加载数据并建立三个子集（可重复调用，幂等）。"""
        split = get_or_create_split(
            data_root=self.data_root,
            split_dir=self.split_dir,
            seed=self.seed,
            val_ratio=self.val_ratio,
            download=self.download,
            force_recreate=self.force_recreate,
        )
        self._split = split

        base_train = datasets.CIFAR100(
            root=str(self.data_root), train=True, download=self.download
        )
        base_test = datasets.CIFAR100(
            root=str(self.data_root), train=False, download=self.download
        )
        if len(base_train) != NUM_TRAIN_OFFICIAL:
            raise RuntimeError(
                f"官方训练集数量异常: 期望 {NUM_TRAIN_OFFICIAL}, 实际 {len(base_train)}"
            )
        if len(base_test) != NUM_TEST_OFFICIAL:
            raise RuntimeError(
                f"官方测试集数量异常: 期望 {NUM_TEST_OFFICIAL}, 实际 {len(base_test)}"
            )

        train_tf = build_transforms(
            self.img_size, training=True, mean=self.mean, std=self.std,
            train_aug=self.train_aug,
        )
        eval_tf = build_transforms(
            self.img_size, training=False, mean=self.mean, std=self.std
        )

        self._train_ds = _TransformSubset(base_train, split["train_indices"], train_tf)
        self._val_ds = _TransformSubset(base_train, split["val_indices"], eval_tf)
        self._test_ds = _TransformSubset(base_test, split["test_indices"], eval_tf)
        return self

    # ------------------------------------------------------------- DataLoader

    def _loader(self, dataset, shuffle: bool, drop_last: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=drop_last,
        )

    def train_loader(self) -> DataLoader:
        """训练 DataLoader：shuffle=True, drop_last=True。"""
        self._ensure_prepared()
        return self._loader(self._train_ds, shuffle=True, drop_last=True)

    def val_loader(self) -> DataLoader:
        """验证 DataLoader：不打乱、不丢尾（评估结果可精确复现）。"""
        self._ensure_prepared()
        return self._loader(self._val_ds, shuffle=False, drop_last=False)

    def test_loader(self) -> DataLoader:
        """测试 DataLoader：官方测试集全量，不打乱、不丢尾。"""
        self._ensure_prepared()
        return self._loader(self._test_ds, shuffle=False, drop_last=False)

    def _ensure_prepared(self) -> None:
        if self._train_ds is None:
            self.prepare()

    # -------------------------------------------------------------- 只读信息

    @property
    def split(self) -> Dict:
        self._ensure_prepared()
        return self._split

    @property
    def train_indices(self) -> np.ndarray:
        return self.split["train_indices"]

    @property
    def val_indices(self) -> np.ndarray:
        return self.split["val_indices"]

    @property
    def test_indices(self) -> np.ndarray:
        return self.split["test_indices"]

    @property
    def num_classes(self) -> int:
        return NUM_CLASSES

    @property
    def class_names(self) -> List[str]:
        """CIFAR-100 细粒度类别名（官方顺序，100 项）。"""
        self._ensure_prepared()
        return list(self._train_ds.dataset.classes)

    @property
    def split_path(self) -> str:
        return self.split["split_path"]

    def summary(self) -> Dict:
        """实验记录用摘要：划分/预处理/加载器配置，可直接写进实验记录。"""
        self._ensure_prepared()
        s = self._split
        return {
            "dataset": s["dataset"],
            "split_seed": s["seed"],
            "val_ratio": s["val_ratio"],
            "split_path": s["split_path"],
            "n_train": s["n_train"],
            "n_val": s["n_val"],
            "n_test": s["n_test"],
            "num_classes": s["num_classes"],
            "img_size": self.img_size,
            "batch_size": self.batch_size,
            "num_workers": self.num_workers,
            "train_aug": list(self.train_aug),
            "mean": list(self.mean),
            "std": list(self.std),
            "pin_memory": self.pin_memory,
        }
