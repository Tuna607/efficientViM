# 实验结果汇总（自动生成）

> 由 `scripts/summarize_results.py` 从 `experiments/runs/*/metrics_test.json` 现算，共 15 组 run；标准差为**样本标准差**（ddof=1, n=3）。
> 训练设备：mps；产物 git commit：2c115c1, 65d95d3。

## 1. 主实验（3 模型 × 3 种子，CIFAR-100 / 64×64）

| 模型 | 参数量 (M) | FLOPs (M) | seeds | Top-1 逐种子 (%) | Top-1 均值±样本标准差 (%) | 极差 (pp) | Top-5 (%) | 训练时长 (min, train_time 累计) |
|---|---:|---:|---|---|---|---:|---|---:|
| **ResNet-18** | 11.23 | 296.2 | 42/2024/2025 | 54.57 / 55.09 / 53.75 | **54.47 ± 0.68** | 1.34 | 82.42 ± 0.41 | 69.6 |
| **EfficientViM-M1** | 5.81 | 68.5 | 42/2024/2025 | 49.60 / 49.45 / 50.56 | **49.87 ± 0.60** | 1.11 | 78.75 ± 0.61 | 53.5 |
| **MobileNetV3-Small** | 1.62 | 11.2 | 42/2024/2025 | 45.45 / 48.28 / 45.73 | **46.49 ± 1.56** | 2.83 | 76.86 ± 1.40 | 49.3 |

## 2. HSM 消融（3 种子，与主实验单变量）

| 实验 | 与主实验的唯一差异 | 参数量 (M) | Top-1 逐种子 (%) | Top-1 均值±标准差 (%) | Δ vs 主实验 (pp) |
|---|---|---:|---|---|---:|
| EfficientViM-M1 | —（主实验参照） | 5.81 | 49.60 / 49.45 / 50.56 | 49.87 ± 0.60 | 参照 |
| EfficientViM-M1 (α: no HSM) | hsm_mode: hsm → none（去掉 HSM 混合器） | 4.79 | 53.04 / 53.32 / 53.16 | 53.17 ± 0.14 | +3.30 |
| EfficientViM-M1 (β: uniform state) | hsm_mode: hsm → uniform_state（state 49/25/9 → 9/9/9） | 5.76 | 50.33 / 50.49 / 49.82 | 50.21 ± 0.35 | +0.34 |

## 3. 效率表（参数量 / FLOPs / 训练时长）

| 模型 | 参数量 (M) | FLOPs (M, 64×64) | 每 epoch 训练 (s) | 总时长 (min, train+val) | 轮数 |
|---|---:|---:|---:|---:|---:|
| ResNet-18 | 11.23 | 296.2 | 27.8 | 72.6 | 150 |
| EfficientViM-M1 | 5.81 | 68.5 | 32.1 | 55.7 | 100 |
| MobileNetV3-Small | 1.62 | 11.2 | 19.7 | 51.3 | 150 |
| EfficientViM-M1 (α: no HSM) | 4.79 | 34.3 | 27.0 | 46.7 | 100 |
| EfficientViM-M1 (β: uniform state) | 5.76 | 51.6 | 30.9 | 53.5 | 100 |

> 注：FLOPs 为 `torch.utils.flop_counter` 在 CPU 上以 64×64 输入单张前向的统计口径（仅计 conv/matmul/bmm/sdpa），与论文 ImageNet 224×224 口径不可直接比较。延迟/吞吐见 `scripts/check_efficiency.py --latency` 的单独产物。
