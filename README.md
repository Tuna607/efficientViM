# EfficientViM 复现项目

深度学习课程期末项目：复现论文 [EfficientViM: VIM with Speed in the Presence of Low Computational Overhead](/Users/shirly/Desktop/EfficientViM.pdf)（CVPR 2025, mlvlab）。

## 项目结构

```
efficientViM-reproduction/
│
├── official/              # 官方代码，尽量保持原样（来源见下）
│
├── src/                   # 自己编写和适配的代码
│   ├── models/            # EfficientViM 模型实现
│   ├── data/              # 数据集加载与预处理
│   ├── engine/            # 训练 / 验证循环
│   └── evaluation/        # 评估与指标计算
│
├── configs/               # 实验配置（模型变体、超参数）
│
├── scripts/               # 训练、测试、评估脚本
│
├── experiments/           # 实验记录和指标汇总
│
├── docs/                  # 论文笔记、架构说明
│
├── tests/                 # 单元测试
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 官方代码来源

- 仓库：<https://github.com/mlvlab/EfficientViM>
- commit：`304340c`（2025-04-22）
- 已复制到 `official/` 并移除其 `.git`，未做其他修改

官方代码中与本课题最相关的部分是 `official/classification/`（ImageNet 图像分类训练框架与 EfficientViM 模型定义）。

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 单元测试（模型构建、前向传播形状、训练/续训/早停组件等）
pytest tests/
```

## 复现实验（训练命令）

统一入口 `scripts/train_experiment.py`：一份 YAML → 训练 → 测试集评估 →
实验记录自动落盘 `experiments/runs/<实验ID>/`（log.csv、best.pt、last.pt、
metrics_test.json、bn_gamma_stats.json、record.yaml）。可选 `--seed` /
`--epochs` / `--smoke`（合成数据秒级冒烟）覆盖配置；断点续训（指向某次
运行的 `last.pt`）与早停分别经配置模板 `configs/experiment_template.yaml`
的 `training.resume` / `training.patience` 启用（正式实验均未启用，
固定预算 + val loss 选模）。

```bash
# 0) 单元/验收测试（模型逐位一致性、消融开关、训练组件）
pytest tests/

# 1) 主实验 9 组：3 份配置 × 3 种子（--seed 依次取 42/2024/2025）
python scripts/train_experiment.py configs/efficientvim_m1.yaml --seed 42
python scripts/train_experiment.py configs/baseline_resnet18.yaml --seed 42
python scripts/train_experiment.py configs/baseline_mobilenetv3_small.yaml --seed 42

# 2) HSM 消融 6 组：2 份配置 × 3 种子（与主实验唯一差异 = model.hsm_mode）
python scripts/train_experiment.py configs/ablation_alpha_none.yaml --seed 42
python scripts/train_experiment.py configs/ablation_beta_uniform.yaml --seed 42

# 3) 评估产物（混淆矩阵/高置信错误样本；需本地 best.pt）
python scripts/dump_eval_artifacts.py

# 4) 复核、效率与汇总（汇总表全部现算，禁止手抄）
python scripts/review_runs.py
python scripts/check_efficiency.py
python scripts/summarize_results.py
python scripts/make_figures.py
```

## 实验计划

- [x] 阅读论文，整理架构笔记（`docs/`）
- [x] 实现 / 适配 EfficientViM 模型（`src/models/`）
- [x] 在小规模数据集上验证训练流程
- [x] 主实验 9 组（3 模型 × 3 种子）+ HSM 消融 6 组，产物入库 `experiments/runs/`
- [x] 结果汇总 / 效率统计 / 可视化脚本与复核报告（见下节）

## 结果汇总、复核与可视化

```bash
# 1) 复核 15 组实验产物（产物完整性、指标自洽、选模口径、单变量消融、协议公平性）
python scripts/review_runs.py            # → experiments/summary/review_checks.csv
# 2) 效率统计：参数量 + FLOPs（64×64，2×MAC 口径，CPU 即可，不需要 fvcore）
python scripts/check_efficiency.py       # → experiments/summary/efficiency_params_flops.json
# 3) 可选：延迟/吞吐（同设备相对比较；正式数字应在训练机 MPS/CUDA 上复测）
python scripts/check_efficiency.py --latency --batches 1 16 64 --warmup 20 --reps 50
# 4) 汇总表：主表 / 消融表 / 效率表（均值 ± 样本标准差，全部现算，禁止手抄）
python scripts/summarize_results.py      # → experiments/summary/{main,ablation}_results.csv, runs_all.csv, summary_tables.md
# 5) 图 1–6：训练曲线、准确率-参数量散点、消融、逐类准确率、效率、过拟合诊断
python scripts/make_figures.py           # → experiments/figures/*.png
```

复核结论、主结果表、消融复核与局限说明见 **[`docs/experiment-review.md`](docs/experiment-review.md)**。
只要 `experiments/runs/` 里新增一组实验（目录名含 `baseline_resnet18` / `baseline_mobilenetv3` /
`efficientvim_m1` / `ablation_alpha_none` / `ablation_beta_uniform`），上述脚本会自动把它纳入汇总与出图。

> 图表与表格均为英文标注（跨机器无中文字体依赖），中文图注写在报告正文中。

## 已知问题与平台注意事项

- **timm 必须 0.5.4**：官方代码 `import timm.layers`（需 timm ≥ 0.6.13）
  与官方 requirements（pin 0.5.4）矛盾；本仓库 `src/models` 改 2 行
  import 路径适配，`scripts/smoke_test.py` 以运行时别名垫片验证官方
  原版代码可注册（未修改 `official/` 任何文件）。
- **torch 固定 2.8.0**：torch 2.15 在 macOS 14.6 的 MPS 后端对转置非连续
  3D matmul（HSMSSD 的 `x @ AB.transpose(-2,-1)` 模式）原生崩溃；
  2.8.0 实测 6/6 探针通过。国内安装建议走镜像。
- **num_workers**：Windows 开发机默认 0（configs 模板已固定）；Mac MPS
  可调 2–4，调整后写入 record.yaml。
- **batch ≥ 2**：train 模式 BatchNorm 在 1×1 空间特征上 batch=1 会崩溃
  （EfficientViM stage3 输出空间 1×1），训练与评估均需 batch ≥ 2。
- **显存峰值无 MPS API**：torch.mps 无等价 `max_memory_allocated`，
  效率表显存列留空（平台硬限制）；延迟/吞吐数字见
  `experiments/summary/efficiency_latency_mps.csv`。
- **小批量预热失稳**：LayerScale 预热期 BN γ 梯度噪声大，小批量
  （batch ≤ 4）+ 激进学习率下个别种子可失稳（官方模型已知现象，
  docs/model-design.md §6）；正式 batch=64 未复现，训练脚本遇非有限
  损失会立即中止并给出 BN γ 诊断。
