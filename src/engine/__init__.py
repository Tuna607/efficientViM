"""训练引擎：单设备训练/验证循环（阶段 3 起逐步扩展）。"""

from .trainer import fit, train_one_epoch, validate_one_epoch

__all__ = ["train_one_epoch", "validate_one_epoch", "fit"]
