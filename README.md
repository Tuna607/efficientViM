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

# 单元测试（模型构建、前向传播形状等）
pytest tests/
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
