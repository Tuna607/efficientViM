# experiments/：实验记录与结果汇总

本目录存放**原始结果与记录**，不入库数据集/权重（见 .gitignore）。

```
experiments/
├── splits/                 # CIFAR-100 划分索引 JSON（固定种子生成，入库锁定划分）
│   └── cifar100_split_seed42_val10.json
├── templates/              # 实验记录模板（每次实验复制一份填写）
│   ├── experiment_record.md
│   └── results_seeds_template.csv
└── runs/                   # （训练框架完成后）每个实验一个目录：
    └── <实验编号>/          # 配置副本 + 日志 + 指标 JSON/CSV + 曲线图
```

规则（指导书 §9）：
1. 每个实验 = 一个 `<实验编号>` 目录，含配置副本、完整命令、日志、原始指标。
2. 主表由汇总脚本从原始结果生成，禁止手工抄写均值。
3. 原始结果与汇总结果分开存放。
4. 每次实验的 `record.yaml` 必须含 `judgment`（支持/不支持哪个假设）与 `next`（下一步），
   `status` 只能是 `planned` / `completed`；批量补写用 `scripts/fill_record_judgment.py`（文字由产物现算）。
5. 逐样本预测 `predictions.npz` **必须入库**（每组约 0.3–0.6 MB，是校准/分位分析唯一的原始数据源），
   已由 `.gitignore` 白名单放行；生成命令 `scripts/dump_eval_artifacts.py`（需本地 `best.pt`）。
   权重 `best.pt` / `last.pt` 仍不入库。
