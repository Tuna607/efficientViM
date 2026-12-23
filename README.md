# EfficientViM 复现项目

深度学习课程期末项目：复现 **EfficientViM: Efficient Vision Mamba with Hidden State Mixer based State Space Duality**
（Sanghyeok Lee, Joonmyung Choi, Hyunwoo J. Kim；CVPR 2025, pp. 14923–14933；
官方代码 [mlvlab/EfficientViM](https://github.com/mlvlab/EfficientViM)）。

实验对象是官方模型族中的最小变体 **EfficientViM-M1**：在 CIFAR-100（统一缩放至 64×64）上从零训练，
与 ResNet-18、MobileNetV3-Small 在同一划分/增强/优化器协议下对比，并做 HSM 混合器消融（α/β）。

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
├── experiments/           # 实验记录和指标汇总（runs/ 产物已入库，summary/ 现算表）
│
├── data/                  # 数据目录不入库，仅含获取说明 README.md
│
├── docs/                  # 论文笔记、架构说明、过程记录（reports/）
│
├── paper/                 # 复现报告终版（深度学习报告v2.4.docx）与图源（figures/）
│
├── tests/                 # 单元测试
│
├── README.md
├── requirements.txt       # 直接依赖（含版本决策注释）
├── requirements.lock      # 实测环境全量锁定（含传递依赖，严格复现用）
├── pyproject.toml
├── LICENSE
└── .gitignore
```

## 官方代码来源

- 仓库：<https://github.com/mlvlab/EfficientViM>
- commit：`304340c`（2025-04-22）
- 已复制到 `official/` 并移除其 `.git`，未做其他修改

官方代码中与本课题最相关的部分是 `official/classification/`（ImageNet 图像分类训练框架与 EfficientViM 模型定义）。

## 数据获取

CIFAR-100（100 类，50 000 训练 / 10 000 测试）不随仓库分发，需先下载到 `data/`：

```bash
# 方式 A：国内网络直连 cs.toronto.edu 过慢时用它（GitHub 镜像副本，md5 与官方逐字节一致）
python scripts/download_cifar100_mirror.py            # → data/cifar-100-python.tar.gz，自动校验 md5
python scripts/download_cifar100_mirror.py <目标路径>   # 可选：指定 tar.gz 落盘位置（默认 data/）

# 方式 B：让 torchvision 自己下载（首次运行训练脚本时自动触发，走官方源）
python scripts/train_experiment.py configs/efficientvim_m1.yaml --seed 42
```

- 下载脚本退出码：`0` 成功、`1` 下载失败、`2` md5 不符（删除文件重试或改回官方源）。
- 校验通过后无需解压：`torchvision.datasets.CIFAR100` 发现 `data/cifar-100-python.tar.gz`
  已存在且 md5 正确时会直接解压，不会重复下载。
- **划分是锁定的**：`experiments/splits/cifar100_split_seed42_val10.json` 记录 seed=42
  分层抽取 10% 训练集作验证的索引，已入库；所有实验复用同一文件，保证 15 组可比。
  换机器只要保留该文件与 `data/`，即可复现同一划分。
- 数据目录 `data/` 与权重 `*.pt`、预测 `*.npz` 的体积原因见 `.gitignore`；
  `experiments/runs/*/predictions.npz` 已单独放行（见"预期产物"）。

## 快速开始

```bash
# 安装依赖（常规复现装直接依赖；严格复现同环境可装锁定文件）
pip install -r requirements.txt
# pip install -r requirements.lock   # 实测环境全量快照（macOS arm64/MPS 口径）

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

## 预期产物与预期精度

一次完整复现（15 组 = 主实验 9 + 消融 6）后，每个 `experiments/runs/<实验ID>/` 应包含：

| 文件 | 内容 | 入库 |
|---|---|---|
| `log.csv` | 逐 epoch 的 train/val loss、top-1、学习率、耗时 | ✅ |
| `metrics_test.json` | 测试集 top1/top5/macro、逐类准确率、best_epoch | ✅ |
| `bn_gamma_stats.json` | 各 BN 层 γ 的 min/max/mean（预热稳定性诊断） | ✅ |
| `record.yaml` | 配置 + 运行元信息（seed/device/params/commit/command）+ `judgment`/`next` 判定字段 | ✅ |
| `confusion_matrix.json`、`error_cases.json` | 混淆矩阵（计数 + 行归一化）、全部误分类样本及置信度 | ✅ |
| `predictions.npz` | 全量 softmax 概率 `[10000,100]` + `targets`（校准/分位分析用） | ✅ 白名单放行，每组约 3.6 MB |
| `best.pt`、`last.pt` | 最优权重与续训快照（含 optimizer/scheduler/RNG），约 20 MB/组 | ❌ 超仓库容量，仅本地 |

`predictions.npz` 由 `scripts/dump_eval_artifacts.py` 从本地 `best.pt` 纯推理生成
（会先校验重算 top1 与 `metrics_test.json` 逐位一致，不一致即中止，不会写入错误产物）。
**无权重时该文件不会生成**，此时 `experiments/summary/review_checks.csv` 会把
"逐样本预测产物"标为 INFO 而非 FAIL。

预期精度（test top-1，均值 ± 样本标准差，3 种子；实测值见 `experiments/summary/summary_tables.md`）：

| 条件 | 预期区间 | 实测 |
|---|---|---|
| ResNet-18 | 53.5–55.5% | 54.47 ± 0.68 |
| EfficientViM-M1 | 49.0–51.0% | 49.87 ± 0.60 |
| MobileNetV3-Small | 45.0–48.5% | 46.49 ± 1.56（种子波动最大，极差 2.83 pp） |
| α（去掉 HSM） | 53.0–53.5% | 53.17 ± 0.14 |
| β（state 统一 9/9/9） | 49.5–51.0% | 50.21 ± 0.35 |

判读标准：三模型落在上述区间、且 α 比主实验高约 3 pp，即视为复现成功；
若整体偏低，优先检查增强配方（本仓库只有 `random_crop + horizontal_flip`）与 epochs 预算
（EfficientViM 100 / 基线 150），而不是先怀疑代码。

## 提交清单

最终提交内容（代码 / 产物 / 文档 / 报告）见
**[`docs/reports/submission-checklist.md`](docs/reports/submission-checklist.md)**；
过程记录（周报、会议记录）见 `docs/reports/`。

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
# 3) 延迟/吞吐：预热 50 次、每进程 3 轮、跑 3 个独立进程后取中位（跨进程漂移远大于轮间漂移）
python scripts/check_efficiency.py --latency --batches 1 16 64 --warmup 50 --reps 50 --repeat 3 --threads 4
#    重复上面这条 3 次 → 把 3 份 CSV 合并成正式表
python scripts/merge_latency_runs.py <p1.csv> <p2.csv> <p3.csv>   # → experiments/summary/efficiency_latency.csv
# 3b) 可选：CPU 进程 RSS 峰值增量（显存峰值的代理口径，仅相对可比）
python scripts/check_efficiency.py --mem-proxy                     # → experiments/summary/efficiency_mem_proxy.csv
# 4) 汇总表：主表 / 消融表 / 效率表（均值 ± 样本标准差，全部现算，禁止手抄）
python scripts/summarize_results.py      # → experiments/summary/{main,ablation}_results.csv, runs_all.csv, summary_tables.md
# 5) 图 1–7：训练曲线、准确率-参数量散点、消融、逐类准确率、效率、过拟合诊断、混淆结构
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
- **显存峰值无 MPS API**：torch.mps 无等价 `max_memory_allocated`，效率表显存列留空
  （平台硬限制，报告按"未测"处理）。替代口径：`check_efficiency.py --mem-proxy`
  在 CPU 上测进程 RSS 峰值增量（batch-1 下 0.1–1.5 MB 量级，只能说明"激活不是瓶颈"，
  不可当显存绝对值）；MPS 延迟见 `experiments/summary/efficiency_latency_mps.csv`。
- **CPU 延迟跨进程漂移**：同一台机器在不同进程间，batch-1 中位数可差 ±30%（CPU 频率/后台占用），
  进程内轮间却只有 ±0.3 ms。所以正式数字必须"多进程 × 多轮取中位"
  （`--repeat 3` + `merge_latency_runs.py`），单次测量不可直接写进报告。
- **小批量预热失稳**：LayerScale 预热期 BN γ 梯度噪声大，小批量
  （batch ≤ 4）+ 激进学习率下个别种子可失稳（官方模型已知现象，
  docs/model-design.md §6）；正式 batch=128 未复现，训练脚本遇非有限
  损失会立即中止并给出 BN γ 诊断。

## 许可

自研代码（`src/`、`scripts/`、`tests/` 等）以 MIT 许可发布，见 `LICENSE`；
`official/` 为 [mlvlab/EfficientViM](https://github.com/mlvlab/EfficientViM)
原代码（MIT License），按原样分发、未做修改。
