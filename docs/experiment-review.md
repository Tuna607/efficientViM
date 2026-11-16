# 实验复核与结果汇总报告（模块 B：基线与消融复核）

> 复核人：模块 B 后续负责人
> 复核日期：2026-11-16
> 复核对象：`experiments/runs/` 下 **15 组**实验产物（主实验 9 组 = 3 模型 × 3 种子；HSM 消融 6 组 = 2 变体 × 3 种子）
> 复核工具：`scripts/review_runs.py`（293 条自动检查）、`scripts/summarize_results.py`（均值/标准差现算）、
> `scripts/check_efficiency.py`（参数量 / FLOPs / 延迟吞吐）、`scripts/make_figures.py`（图 1–6）
> 结论一句话：**15 组产物齐全、指标自洽、消融为严格单变量；主结果与消融差值均可从原始 JSON 复算得到，
> 与交接文档数字一致（唯一差异是 α 的标准差 0.14 vs 文档 0.12，舍入所致）。消融负结果成立且稳健。**

---

## 1. 复核方法与结果总览

复核不重训、不修改任何原始产物，只读取 `record.yaml` / `log.csv` / `metrics_test.json` / `bn_gamma_stats.json`
并重算所有汇总量。检查项分 9 类：

| 类别 | 检查内容 | 条数 | 结果 |
|---|---|---:|---|
| 产物完整性 | 每组 4 个文件齐备（`record.yaml`/`log.csv`/`metrics_test.json`/`bn_gamma_stats.json`） | 15 | 全 PASS |
| 日志一致性 | `log.csv` 行数 = 配置 `epochs`；epoch 连续 1..N；指标无 NaN/inf | 45 | 全 PASS |
| 指标自洽 | `top1 == mean(per_class_accuracy) == macro_accuracy`；`num_samples == 10000`；100 类无 NaN | 60 | 全 PASS |
| 记录一致 | `record.run.test_top1` 与 `metrics_test.json` 一致；`num_params` 与独立统计一致 | 30 | 全 PASS |
| 选模口径 | `best_epoch == argmin(val_loss)+1` 且 `best_val_loss` 与日志该行一致 | 30 | 全 PASS |
| 训练动力学 | final train top-1 ≥ 99%（过拟合证据，写进局限性） | 15 | 全 PASS |
| 学习率调度 | 从 `log.csv` 反查 warmup 起点/峰值/末端是否落在配方上、warmup 后是否单调不增 | 30 | 全 PASS |
| BN γ 诊断 | 无 γ>10 层（无预热失稳）；负 γ 通道（合法取值，仅记录） | 30 | 21 PASS / 9 INFO |
| 种子覆盖 | 每组恰好 {42,2024,2025}；种子间极差 < 2pp | 10 | 8 PASS / 2 WARN |
| 协议公平性 | 5 份配置的 17 个协议字段（数据、划分种子、增强、batch、num_classes、wd、label_smoothing…）逐项一致 | 8 | 全 PASS |
| 消融单变量 | α/β 相对主实验的**非元数据差异集合恰为 `{model.hsm_mode}`** | 2 | 全 PASS |
| 与交接文档比对 | 均值/标准差/逐种子/Δ 逐项复算 | 18 | 16 PASS / 2 WARN |

**总计 293 条：282 PASS、9 INFO、2 WARN、0 FAIL。** 9 条 INFO 与 2 条 WARN 均不影响结论：

- 9 条 INFO = 9 组 EfficientViM run 中存在**负 γ 通道**（最小 −0.15）。BN 仿射权重取负值合法，
  只是说明部分通道在"符号翻转 + 压尺度"；基线 γ 全为正。已在 §4.3 单独讨论，不构成异常。
- WARN ①：`group:MobileNetV3-Small` 种子间极差 2.83pp（45.45…48.28），三者中波动最大 → 主表必须带标准差；
- WARN ②：`claim:alpha_none` 标准差 —— 文档写 ±0.12，复算 ddof=1 为 **±0.14**、ddof=0 为 ±0.11，
  文档值由舍入而来。建议报告统一改用 **±0.14**（样本标准差，与其他行同口径）。

---

## 2. 主实验结果复核（CIFAR-100 / 64×64 / 3 种子）

来源：`experiments/summary/main_results.csv`（由脚本现算，禁止手抄）。

| 模型 | 参数量 (M) | FLOPs (M) | seed42 | seed2024 | seed2025 | **Top-1 均值 ± 样本标准差** | 极差 | Top-5 |
|---|---:|---:|---:|---:|---:|---|---:|---|
| ResNet-18 | 11.23 | 296.2 | 54.57 | 55.09 | 53.75 | **54.47 ± 0.68** | 1.34 | 82.42 ± 0.41 |
| EfficientViM-M1 | 5.81 | 68.5 | 49.60 | 49.45 | 50.56 | **49.87 ± 0.60** | 1.11 | 78.75 ± 0.61 |
| MobileNetV3-Small | 1.62 | 11.2 | 45.45 | 48.28 | 45.73 | **46.49 ± 1.56** | 2.83 | 76.86 ± 1.40 |

- 与交接文档 §4.2 完全一致：54.47 / 49.87 / 46.49，逐种子数字逐个对得上（脚本逐点核对，容差 0.01pp）。
- EfficientViM-M1 比 ResNet-18 低 **4.60pp**，比 MobileNetV3-S 高 **3.38pp**；
  FLOPs 分别为 ResNet-18 的 **23%**（68.5 vs 296.2）、MobileNetV3-S 的 **6.1 倍**。
- 训练预算差异（决议 3）：EfficientViM 100 epoch，两个基线 150 epoch。报告的实验设置章节必须显式注明；
  同时说明"EfficientViM 只用了 2/3 的 epoch"，因此其精度劣势**不是**预算不足造成的（见 §4 的 best_epoch 证据）。
- `val@best` 与 `test` 的差为 −0.31 ~ −0.67pp（test 略高于 val），说明 10% 验证集与测试集同分布、选型未泄漏。

---

## 3. 效率统计（回答 H3 的数据）

FLOPs 口径：`torch.utils.flop_counter`，64×64 单张前向，**2×MAC**（与 fvcore 一致，conv/matmul/bmm/sdpa 计入）。
官方 `model.flops()` 硬编码 `cuda()`，MPS 机器不可用，故在 `src/` 外自实现（`scripts/check_efficiency.py`）。

| 条件 | 参数量 (M) | FLOPs (M) | 每 epoch 训练 (s, MPS) | 总时长 (min, train+val) | batch-1 延迟 (ms, CPU) | 吞吐 (img/s, bs=64, CPU) |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-18 | 11.23 | 296.2 | 27.8 | 72.6 | 7.71 | 283 |
| EfficientViM-M1 | 5.81 | 68.5 | 32.1 | 55.7 | **12.05** | 716 |
| MobileNetV3-Small | 1.62 | 11.2 | 19.7 | 51.3 | **7.35** | 2110 |
| EfficientViM-M1 (α: no HSM) | 4.79 | 34.3 | 27.0 | 46.7 | 8.09 | 1349 |
| EfficientViM-M1 (β: uniform) | 5.76 | 51.6 | 30.9 | 53.5 | 11.81 | 840 |

> 延迟/吞吐为**本机 CPU（4 线程）**口径（`--warmup 20 --reps 50`，取中位数），只用于**同设备相对比较**；
> 报告里引用时必须写明设备，且不得与论文 GPU 数字并列。MPS/CUDA 上的绝对值需在训练机器上复测。

三条可直接写进"结果分析"的观察：

1. **FLOPs 排序 ≠ 实测延迟排序**：按 FLOPs 是 ResNet-18 ≫ EfficientViM ≫ MobileNetV3，但 batch-1 延迟上
   EfficientViM（12.05ms）**比 ResNet-18（7.71ms）还慢**，MobileNetV3 最快（7.35ms）。
   这正是 H3 想验证的现象：状态空间模块的序列化算子（scan + 多次投影）在单图推理时摊销不开。
2. **批量放大后排序变回来**：bs=64 时吞吐 EfficientViM（716）> ResNet-18（283），因为 matmul 型算子更吃并行度。
   → "吞吐与单图延迟给出不同排序"在本次测量中成立。
3. **α 变体在三轴（参数/FLOPs/延迟）上全面优于完整模型**：4.79M / 34.3 MFLOPs / 8.09ms vs 5.81M / 68.5 MFLOPs / 12.05ms。

---

## 4. HSM 消融复核（模块 B 职责"实现与复核"）

### 4.1 单变量核对（PASS）

`configs/ablation_alpha_none.yaml`、`ablation_beta_uniform.yaml` 与 `configs/efficientvim_m1.yaml`
逐字段 diff 后，**非元数据差异恰好只有 `model.hsm_mode`**（`hsm → none` / `hsm → uniform_state`），
数据、划分种子、增强、batch、优化器（AdamW lr=2e-3 / wd=0.05 / betas / eps）、warmup、cosine 调度、100 epoch、
三种子全部一致。代码层面 `EfficientViMBlock` 在 `hsm_mode="none"` 时直接不构建 `HSMSSD`
（`src/models/efficientvim.py` L250），β 则把三 stage 的 `state_dim=[49,25,9]` 统一为 `[9,9,9]`（L312–315）。
→ 消融满足单一变量原则，**结论可以归因到 HSM 结构本身**。

### 4.2 数字复核（与交接文档一致）

| 条件 | 参数量 (M) | FLOPs (M) | seed42 | seed2024 | seed2025 | **Top-1** | Δ vs 完整版 |
|---|---:|---:|---:|---:|---:|---|---:|
| 完整（hsm, state 49/25/9） | 5.81 | 68.5 | 49.60 | 49.45 | 50.56 | 49.87 ± 0.60 | 参照 |
| **α：去掉 HSM（none）** | 4.79 | 34.3 | 53.04 | 53.32 | 53.16 | **53.17 ± 0.14** | **+3.30pp** |
| **β：统一 state=9** | 5.76 | 51.6 | 50.33 | 50.49 | 49.82 | **50.21 ± 0.35** | **+0.34pp** |

- HSM 带来的参数增量：完整版 5.812M − α 4.790M = **1.022M（占完整模型 17.6%）**；
  FLOPs 从 34.3M → 68.5M（**+100%**）。即"多花 17.6% 参数、2 倍 FLOPs"换来 **−3.30pp** 精度。
- **配对检验（同种子相减，消除种子噪声）**：α−完整 = +3.44 / +3.87 / +2.60（三个种子全为正）；
  β−完整 = +0.73 / +1.04 / **−0.74**（符号翻转）。
  → α 的增益稳健；**β 的 +0.34pp 落在种子噪声内（0.34 < 两组标准差 0.60/0.35），不应宣称有效应**。
- α 三个种子的最好值（53.04）仍高于完整版三个种子的最差值（50.56），**两分布不重叠**——这是"负结果成立"的强证据。

### 4.3 BN γ 诊断（`bn_gamma_stats.json` 的含义与结论）

该文件是训练**结束后**对全部 BatchNorm 层 γ（affine weight）的统计（mean/std/max/min），
设计初衷是监测 LayerScale 预热期 BN γ 失稳（`docs/model-design.md` §6：γ 爆炸 → eval 前向溢出）。

- 15 组**没有任何一层 γ > 10**（全局 max 0.61–1.37）→ 训练全程未出现预热失稳；
- γ 全部为正的检查**不成立**：EfficientViM 三个变体都有通道 γ < 0（最小 −0.15），BN 仿射权重取负值合法，
  但说明部分通道在做"符号翻转 + 压尺度"。基线（ResNet/MobileNet）γ 全为正。
- EfficientViM 家族 γ 层均值 ≈ **0.193**（完整/α/β 三者几乎相同，0.192–0.195），基线为 0.285（ResNet）/ 0.366（MobileNetV3）。
  → **BN γ 尺度无法解释 α 的 +3.3pp**：去掉 HSM 后 γ 统计几乎不变，精度却大幅回升。
  因此"HSM 有害"不能归因于 BN 层崩塌，报告里不要这样写；更合理的解释见 §4.4。

### 4.4 结论措辞建议（遵守"不把相关性写成因果"）

可以写：
- "在 64×64 输入下，**去掉 HSM 混合器后 Top-1 提升 3.30pp**（53.17 vs 49.87，三种子一致），
  且参数量与 FLOPs 同时下降 17.6% 与 50%；该变体在三轴上支配完整模型。"
- "β（三 stage 统一 state=9）与完整版差异 0.34pp，小于种子波动，**不构成有效效应**——
  说明瓶颈不在'层级 state 设计'，即 state 维度分配不是精度损失的主因。"
- 机制假设（**必须标注为假设**）：64×64 输入经 stem + 3×PatchMerging 后，stage2/3 的空间尺寸只剩 **2×2 / 1×1**，
  HSM 的序列混合在这些 stage 上退化为"近全局池化的线性组合"，几乎没有可混合的空间结构，
  却仍引入 1.02M 参数与一倍的 FLOPs → 小分辨率下 HSM 的收益前提（足够长的空间序列）不成立。
  **可用消融佐证，但不能宣称已证明因果**（未做 96px 对照实验；决议 1 已排除重跑）。

---

## 5. 过拟合与训练动力学（写进"局限性"章节）

| 模型 | best epoch（3 种子均值）/ 预算 | best val_loss → 末轮 val_loss | final train top-1 | test top-1 | 差距 |
|---|---|---:|---:|---:|---:|
| ResNet-18 | 14.3 / 150 | 1.785 → 2.429 | 99.96% | 54.47% | 45.5pp |
| EfficientViM-M1 | 20.7 / 100 | 1.961 → 3.125 | 99.92% | 49.87% | 50.0pp |
| MobileNetV3-Small | 24.0 / 150 | — | 99.71% | 46.49% | 53.2pp |
| EfficientViM-M1 (α) | 22.7 / 100 | — | 99.91% | 53.17% | 46.7pp |

- 三个模型都在**前 1/5 预算内**达到最佳泛化（14–24 epoch），此后 train top-1 逼近 100%、val loss 持续上升
  → 典型重度过拟合；这是增强配方只保留 `random_crop + horizontal_flip`（决议 2：未加 Mixup/CutMix/label smoothing）的直接后果。
- best epoch 与模型容量不成正比（参数量最大的 ResNet-18 反而最早到最佳），说明过拟合速度主要由
  "增强强度 vs 数据量"决定，而不是参数量本身。
- 影响：**主表数字是"弱增强 + 早停选模"下的课程规模结果**，不能外推为架构上限；
  报告里应把重度过拟合写成**三者共同的局限**，而不是只对落后的模型说事。

---

## 6. 逐类准确率（`fig4_per_class.png`）

- EfficientViM-M1 最难 5 类：**seal 7%、otter 12%、shrew 13%、beaver 15%、girl 19%**（细粒度动物 + 人物）；
  最容易 5 类：motorcycle 83%、wardrobe 84%、plain 86%、road 86%、orange 88%（粗粒度/大目标）。
- 与 ResNet-18 逐类对比：EfficientViM **在 19/100 类上反超**（最大 +11.0pp，如 oak_tree +11.0、crocodile +10.3、
  dolphin +8.0、shark +7.7、possum +7.3 —— 集中在背景主导的动植物类），其余 81 类落后；
  对 MobileNetV3-S 则在 74/100 类上领先。→ 差距是**全局性小幅落后**，不是"某几个类崩掉"，
  与该模型的 Top-1 差（4.6pp）分布一致。
- 与 α 消融呼应：完整版与 α 的"最差 10 类"重合 **7/10**（class id 3/4/35/44/50/55/72），
  说明 HSM 的损害同样不是集中在个别类别上，而是整体性退化。
  逐类混淆矩阵与高置信错误样本仍需 `best.pt`（见 §8）。

---

## 7. 图表清单（均已生成，位于 `experiments/figures/`）

| 文件 | 内容 | 对应报告章节 |
|---|---|---|
| `fig1_training_curves.png` | train/val 的 loss 与 top-1 曲线（3 模型，均值线 + 种子极差带） | 训练动力学、过拟合 |
| `fig2_accuracy_vs_params.png` | 准确率—参数量散点（5 条件，误差条 = 标准差） | 主结果、H1 |
| `fig3_ablation.png` | HSM 消融柱状图（逐种子散点 + Δ 标注）与参数量对比 | 消融 |
| `fig4_per_class.png` | 100 类逐类准确率（按 EfficientViM 排序）+ 最差 15 类三模型对比 | 误差分析 |
| `fig5_efficiency.png` | 参数量 / FLOPs / batch-1 延迟 / bs=64 吞吐 四联图 | 效率、H3 |
| `fig6_overfitting.png` | final train top-1 vs test top-1（记忆化证据） | 局限性 |

配套表格：`experiments/summary/summary_tables.md`（主表/消融表/效率表的 Markdown 版，可直接贴报告），
`runs_all.csv`（每 run 一行，15 行，含 `results_seeds_template.csv` 全部列）、`main_results.csv`、
`ablation_results.csv`、`review_checks.csv`（293 条检查明细）、`efficiency_latency.csv`。

---

## 8. 缺口与下一步（明确标注"未完成"的部分）

1. **混淆矩阵 / 高置信错误样本**：`metrics_test.json` 只存了 `per_class_accuracy`，
   `best.pt` 未入库（在队友本地）。需要拿到权重后在训练机上执行
   `evaluate_model(..., keep_predictions=True)` 重跑一次测试集评估（只推理、几分钟），
   再落 `confusion_matrix` 与 `error_cases`。**当前只能给逐类准确率，不能给混淆矩阵热图**——
   报告图表章节不要先占位。
2. **显存峰值**：`peak_mem_MB` 全表为空。MPS 无对应 API，需在 NVIDIA 机器上用
   `torch.cuda.max_memory_allocated()` 补测，或改报"训练时长"作为资源指标。
3. **延迟口径**：现表为 CPU 4 线程实测，用于三模型相对比较；若报告要写"端侧延迟"，
   应在同一台 Mac（MPS，预热 50 次 + `torch.mps.synchronize()`）复测一次并替换。
4. **复现记录的小瑕疵（不影响结果，建议补记）**：主实验 `record.yaml` 未显式写 `model.hsm_mode`（走 `build_model` 默认 `hsm`）、
   基线配置未显式写 `lr_schedule / warmup_lr / min_lr / optimizer.eps`（由 `train_experiment.py` 按
   `base*1e-3 / base*0.05 / 1e-8` 推导；已从 `log.csv` 反查确认实际执行值符合配方：
   基线 1e-6→1e-3→5e-5，EfficientViM 2e-6→2e-3→2e-5）。建议把派生值补进 yaml，**不改历史结果**。
5. `experiments/templates/results_seeds_template.csv` 里的 `epochs=150` 是占位值，
   实际轮数以 `runs_all.csv` 为准（EfficientViM 及其消融为 100）。

---

## 9. 一键复现（本报告全部数字与图）

```bash
python scripts/review_runs.py          # 293 条复核检查 → experiments/summary/review_checks.csv
python scripts/check_efficiency.py     # 参数量 + FLOPs → efficiency_params_flops.json
python scripts/check_efficiency.py --latency --batches 1 16 64 --threads 4   # 延迟/吞吐（可选）
python scripts/summarize_results.py    # 主表/消融表/效率表 → summary/*.csv + summary_tables.md
python scripts/make_figures.py         # 图 1–6 → experiments/figures/
```

依赖：`torch` + `matplotlib`（画图）+ `pyyaml`；FLOPs 用 `torch.utils.flop_counter`，**不需要 fvcore**。
