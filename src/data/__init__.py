"""CIFAR-100 数据模块（模块 B / 数据与评测负责人）。

统一接口约定 v1：
- 数据集：CIFAR-100，官方训练/测试集；训练集再按固定种子分层划分 10% 验证集。
- 划分索引持久化到 JSON（默认 experiments/splits/），保证三种模型使用完全相同的划分。
- 模型输入 [B, 3, H, W]（H=W=img_size，由实验配置决定，默认 32）。
- 输入分辨率未拍板前不要单独修改；本模块通过 img_size 参数支持任意方形输入。
"""
from .cifar100 import (
    CIFAR100DataModule,
    CIFAR100_MEAN,
    CIFAR100_STD,
    DEFAULT_IMG_SIZE,
    DEFAULT_SPLIT_SEED,
    DEFAULT_VAL_RATIO,
    build_transforms,
    get_class_names,
    get_or_create_split,
    load_split_indices,
    make_stratified_split,
    save_split_indices,
)

__all__ = [
    "CIFAR100DataModule",
    "CIFAR100_MEAN",
    "CIFAR100_STD",
    "DEFAULT_IMG_SIZE",
    "DEFAULT_SPLIT_SEED",
    "DEFAULT_VAL_RATIO",
    "build_transforms",
    "get_class_names",
    "get_or_create_split",
    "load_split_indices",
    "make_stratified_split",
    "save_split_indices",
]
