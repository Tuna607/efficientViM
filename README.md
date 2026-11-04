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

- [ ] 阅读论文，整理架构笔记（`docs/`）
- [ ] 实现 / 适配 EfficientViM 模型（`src/models/`）
- [ ] 在小规模数据集上验证训练流程
- [ ] 复现论文主表结果，记录到 `experiments/`
