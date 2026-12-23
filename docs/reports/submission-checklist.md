# 最终提交清单

> 口径：**能复算的才算交了**。下表每一项都对应仓库内路径，评审可逐条打开核对；
> 标 ⬜ 的是已知缺口，附原因与补齐方式，不隐藏。

## 1. 代码（可运行、可测试）

| # | 内容 | 路径 | 状态 |
|---|---|---|---|
| 1.1 | 官方代码只读副本（commit `304340c`，未修改） | `official/` | ✅ |
| 1.2 | EfficientViM 适配实现（HSM 三档开关：`hsm` / `none` / `uniform_state`） | `src/models/efficientvim.py` | ✅ |
| 1.3 | 两个基线 + 模型工厂 | `src/models/baselines.py`、`model_factory.py` | ✅ |
| 1.4 | 数据模块（seed=42 分层划分，索引入库）与增强 | `src/data/cifar100.py`、`experiments/splits/` | ✅ |
| 1.5 | 训练引擎（fit / 日志 / `last.pt` 续训 / `patience` 早停 / BN γ 诊断） | `src/engine/trainer.py` | ✅ |
| 1.6 | 评测（top1/top5/macro/逐类/混淆/错误样本/全量概率） | `src/evaluation/` | ✅ |
| 1.7 | 5 份实验配置 + 模板 | `configs/*.yaml` | ✅ |
| 1.8 | 单元/验收测试：**86 passed, 4 skipped**（含与官方模型逐位一致性） | `tests/` | ✅ |

## 2. 实验产物（15 组，全部可追溯）

每组 `experiments/runs/<实验ID>/` 下 7 个文件 × 15 组：

| 文件 | 作用 | 数量 |
|---|---|---|
| `record.yaml` | 配置 + seed/device/params/commit/command + **`judgment` / `next` / `status: completed`** | 15 |
| `log.csv` | 逐 epoch loss / top1 / lr / 耗时 | 15 |
| `metrics_test.json` | 测试 top1/top5/macro、逐类准确率、best_epoch | 15 |
| `bn_gamma_stats.json` | 38 层 BN γ 的 mean/std/min/max | 15 |
| `confusion_matrix.json` | 100×100 混淆计数 + 行归一化 | 15 |
| `error_cases.json` | 全部误分类样本（索引/真实/预测/置信度） | 15 |
| `predictions.npz` | 全量 softmax 概率 `[10000,100]` + targets | ✅ 15 组已入库（约 3.6 MB/组） |
| `best.pt` / `last.pt` | 权重（约 20 MB/组） | ⬜ 本地保存，未入库 |

## 3. 汇总与分析（全部脚本现算，禁止手抄）

| # | 内容 | 路径 |
|---|---|---|
| 3.1 | 主表 / 消融表 / 效率表 + Markdown 版 | `experiments/summary/summary_tables.md`、`main_results.csv`、`ablation_results.csv` |
| 3.2 | 逐 run 明细（含复核扩展列） | `experiments/summary/runs_all.csv` |
| 3.3 | 复核结果（323 条：312 PASS / 9 INFO / 2 WARN / 0 FAIL） | `experiments/summary/review_checks.csv` |
| 3.4 | 延迟表（3 进程 × 3 轮取中位，含进程间极差） | `efficiency_latency.csv`（CPU）、`efficiency_latency_mps.csv`（MPS） |
| 3.5 | 参数量 / FLOPs（2×MAC 口径） | `efficiency_params_flops.json` |
| 3.6 | CPU 内存代理 | `efficiency_mem_proxy.csv` |
| 3.7 | 图 1–7（训练曲线、精度-参数、消融、逐类、效率四联、过拟合、混淆结构） | `experiments/figures/` |

## 4. 文档

| # | 内容 | 路径 |
|---|---|---|
| 4.1 | 复核报告（323 项检查的明细与结论） | `docs/experiment-review.md` |
| 4.2 | 设计决议（64×64 计时依据、HSM 结构与 state 设计） | `docs/model-design.md` |
| 4.3 | 环境与依赖审计（timm 0.5.4、torch 2.8.0 的取舍） | `docs/environment.md`、`docs/dependency-audit.md` |
| 4.4 | 数据与指标基线验证记录 | `docs/data-metrics-baseline.md` |
| 4.5 | 冒烟测试逐 stage 尺寸留痕 | `docs/smoke-test-trace.txt` |
| 4.6 | **周报 4 份 + 会议记录 3 份 + 本清单** | `docs/reports/` |

## 5. 报告与答辩

| # | 内容 | 路径 | 状态 |
|---|---|---|---|
| 5.1 | 报告终稿（7 章 + 附录 A/B/C，11 表 9 图；2026-12-23 修订：224px token 数、过拟合预算口径、复核 323 项、分层划分表述等） | `paper/深度学习报告v2.4.docx`（v2.3 为修订前稿，v2.1 为更早版本） | ✅ |
| 5.2 | 报告源文本 | 已于 2026-12-15 清理过时版本时删除，以 `paper/深度学习报告v2.4.docx` 为准 | — |
| 5.3 | 结构图源文件（可改可重生成） | `paper/figures/fig1_overview.puml`、`fig2_hsmssd.puml` | ✅ |
| 5.4 | 答辩 PPT | — | ⬜ 见 §6-4 |

## 6. 已知缺口（附原因与补齐方式）

| # | 缺口 | 原因 | 补齐方式 |
|---|---|---|---|
| 6-1 | ~~`predictions.npz` 未入库~~ **已补齐（2026-12-10）** | 需 `best.pt` 推理；权重不入库，且旧 `.gitignore` 把 `*.npz` 全忽略了 | 已白名单放行 `experiments/runs/*/predictions.npz`；15 组 `predictions.npz` 已入库（约 3.6 MB/组），`dump_eval_artifacts.py` 逐 run 校验复算 top-1 与 `metrics_test.json` 一致 |
| 6-2 | 显存峰值为空 | `torch.mps` 无 `max_memory_allocated`；无 NVIDIA 机器 | 报告按"未测"表述；已给 CPU RSS 代理（`--mem-proxy`），仅相对可比 |
| 6-3 | 端侧（手机/NPU）延迟未测 | 无设备 | 结论限定为"CPU 4 线程 / MPS，64×64，batch=1" |
| 6-4 | 答辩 PPT | 时间 | 按报告 §5 图表组织，16 页以内 |
| 6-5 | 96×96 / 128×128 复测 | 预算（约 8.3 h/轮） | 已写入"后续工作"；α 的分辨率边界仍属待验证假设 |

## 7. 提交前自检（7 步，全绿才算完）

```bash
# 1) 测试：应与 README 一致（86 passed, 4 skipped）
pytest -q

# 2) 产物复核：必须 0 FAIL；WARN 需在报告中解释
python scripts/review_runs.py

# 3) 汇总表：确认 15 组全在、均值±标准差为 ddof=1
python scripts/summarize_results.py

# 4) 出图：7 张图应全部刷新
python scripts/make_figures.py

# 5) 判定字段：15 组 record.yaml 的 status 均为 completed 且含 judgment/next
python scripts/fill_record_judgment.py --dry-run

# 6) 效率表：确认 process_runs=3、warmup=50、batch-1 进程间极差 ≤ 5%
python - <<'PY'
import csv
rows=list(csv.DictReader(open("experiments/summary/efficiency_latency.csv",encoding="utf-8")))
for r in rows:
    if r["batch_size"]=="1": print(r["display"], r["latency_ms_median"], r["run_spread_ms"], r["process_runs"], r["warmup"])
PY

# 7) 文档链接：README 中的数据获取、预期产物、提交清单三个锚点均可跳转
```

## 8. 评审最可能追问的 5 个问题（已在仓库内备好答案）

| 追问 | 答案所在 |
|---|---|
| 为什么不是 32×32 或 96×96？ | `docs/model-design.md` §2.1 计时表 + 报告 §4.2 |
| 基线与 EfficientViM 轮数不同，公平吗？ | 报告 §4.3；α 同为 100 ep 却更高，说明轮数不是主因 |
| HSM 负增益是不是 BN 崩了？ | `docs/experiment-review.md` §4；γ 统计三者几乎一致，不能用 BN 解释 |
| 延迟数字为什么和 FLOPs 排序不一致？ | `docs/experiment-review.md` §3（四口径四种排序） |
| 结论能推广到 ImageNet 吗？ | 报告 §6：只在 64×64、弱增强、课程预算下成立 |
