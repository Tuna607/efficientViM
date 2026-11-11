# EfficientViM 模型模块设计文档（任务 1 · 第一阶段）

> 分支：`feature/efficientvim-model` ｜ 日期：2026-11-05
> 范围：审查 + 接口设计 + 实现方案，**未修改任何代码**（待确认后进入第二阶段实现）
> 实测环境：macOS 14.6.1 arm64 / Python 3.11.18 / torch 2.8.0 / timm 0.5.4 / MPS

---

## 1. 官方模型结构审查结果

审查对象：`official/classification/models/EfficientViM.py`、`official/classification/models/utils.py`（commit `304340c`，未修改）。

### 1.1 构建入口

- 注册方式：`@register_model` 装饰 `EfficientViM_M1/M2/M3/M4` 工厂函数，经 timm 注册表 + `timm.models.create_model("EfficientViM_M1", num_classes=..., distillation=...)` 构建。
- M1 配置：`embed_dim=[128,192,320]`，`depths=[2,2,2]`，`mlp_ratio=4`，`ssd_expand=1`，`state_dim=[49,25,9]`。
- 实测参数量：**5.81M @ num_classes=100**（CIFAR-100 头）。

### 1.2 HSM 模块（本课题消融对象）

- 定义：`HSMSSD` 类（`EfficientViM.py:14`），即 Hierarchical State-Space Model 的单 stage 记忆单元（HSM = 层级 state_dim + 隐状态融合的设计总称）。
- 调用位置：`EfficientViMBlock.__init__` 中 `self.mixer = HSMSSD(...)`（`EfficientViM.py:58`）；`EfficientViMBlock.forward` 中经 `LayerNorm1D` 后调用（`EfficientViM.py:77`），且**每个 block 都把隐状态 h 向上返回**给 stage→模型，用于多尺度融合头。
- 每个 stage 使用不同 `state_dim`（M1：49/25/9），这是"层级状态设计"的消融点。

### 1.3 SSD 模块实现（HSMSSD 内部）

纯 PyTorch 矩阵形式状态空间（无 Mamba 官方 selective_scan 核、无 Triton/CUDA 自定义算子）：

```
BCdt = dwconv3×3(Conv1×1(x))            # (B, 3N, L)，view 成 (B,3N,H,H) 做局部混合
B,C,dt = split(BCdt)                    # 各 (B,N,L)
A = softmax(dt + A_param)               # (B,N,L)
h = x @ (A*B).transpose(-2,-1)          # (B,C,L)@(B,L,N) -> 隐状态 (B,C,N)
h,z = split(Conv1×1(h))                 # 门控分支 (B,d_inner,N)
h = Conv1×1(h·SiLU(z) + h·D)            # 输出投影 (B,C,N)
y = h @ C                               # (B,C,N)@(B,N,L) -> (B,C,L)
```

前向仅用 Conv1d/2d、softmax、SiLU、matmul、split——MPS 全部原生支持（torch 2.8 探针已验证，含转置非连续 bmm）。

### 1.4 整体结构

| 部分 | 结构 | 尺寸变化（224 输入） |
|---|---|---|
| Stem | 4×（Conv3×3 s2 p1 + BN + ReLU，末层无激活） | 224→14×14，dim=128 |
| Stage1 | 2×block（DWConv→LN→HSMSSD→DWConv→FFN，LayerScale×4 支路） | 14×14, dim128 |
| PatchMerging | 1×1 conv(×4 通道)→DWConv3×3 s2→SE→1×1 conv | 14→7×7, dim192 |
| Stage2 | 2×block | 7×7, dim192 |
| PatchMerging | 同上 | 7→4×4, dim320 |
| Stage3 | 2×block | 4×4, dim320 |
| 分类头 | **多尺度隐状态融合**：4 个头 = 3 个 stage 的 `LN1D→adaptive_avg_pool1d→Linear`（作用于隐状态 h）+ 最终特征 `LN2D→avgpool→Linear`；`z = Σ softmax(weights)ᵢ·headᵢ(x)` | 输出 [B, num_classes] **logits（无 softmax）**，直接配 CE |

### 1.5 输入尺寸约束与限制

1. **输入必须正方形**：HSMSSD 内 `view(B, C, H, H)` 且 `H = int(sqrt(L))`，非正方形输入会崩溃或静默错位。
2. 维度上**任意正方形输入都能运行**（stage 序列长 L 恒为当前空间边长的平方），下限约 16×16。
3. **语义退化**见第 2 节量化表。
4. 训练模式限制（实测发现）：空间 1×1 处的 BatchNorm 在 **batch=1 时抛异常**（`Expected more than 1 value per channel`），batch≥2 正常——训练框架须保证 batch≥2。

### 1.6 timm 相关导入兼容问题（依赖审计已确认，此处汇总对模型的影响）

| 官方代码 | 问题 | 适配方案（全部在 src/ 内完成，不动 official/） |
|---|---|---|
| `EfficientViM.py:7` `from timm.layers import trunc_normal_` | timm 0.5.4 无 `timm.layers`（需 ≥0.6.13） | 改 `from timm.models.layers import trunc_normal_`（等价 API 已验证存在于 0.5.4） |
| `models/utils.py:3` `from timm.layers import SqueezeExcite` | 同上 | 改 `from timm.models.layers import SqueezeExcite` |
| `EfficientViM.py:9` 顶层 `from fvcore.nn import flop_count` + `flops()` 方法内 `model.cuda()` | fvcore 变成模型 import 的硬依赖；`flops()` 在 Mac 必崩 | **从模型文件剥离**：适配版不含 fvcore、不含 flops()；FLOPs 统计由 evaluation 模块（队友）在外部对 nn.Module 计数（fvcore 外部计数已实测可行，34.5 MFLOPs@64×64） |

其余官方代码逐行等价保留。冒烟测试已用运行时别名垫片证明：除上述 3 点外，官方模型代码与 timm 0.5.4 / torch 2.8 / MPS **完全兼容**（MPS 前向反向已通过）。

### 1.7 官方实现事实核查（第三阶段实测补充，修正 §1.3 的部分表述）

| 事实 | 实证 |
|---|---|
| **`bn_weight_init=0` 是死代码**：模型末尾 `self.apply(_init_weights)` 会把**所有** BatchNorm 的 weight 重置为 1.0、bias 置 0，覆盖 ConvLayer 构造时的 `bn_weight_init`（0 或 1 均被覆盖）。新鲜模型实测所有 BN γ=1.0 | 构建后逐层打印 γ 均值=1.0；两模型（官方/适配）同代码，T7 等价性不受影响 |
| **`HSMSSD.A` 是函数惰性参数**：`A = softmax(dt + A.view(1,-1,1))` 中 A_param 沿 softmax 维（L）是常数平移，softmax 平移不变 ⇒ **前向无效、梯度恒为零**，训练中永不更新 | 扰动全部 mixer.A(+100) 后输出仅 fp32 舍入级差异；训练一轮 301/307 张量更新，唯 6 个 mixer.A 不变；梯度实测 < 1e-9 |
| **eval 模式初始化态激活衰减**（修正 §6 旧归因）：衰减**不是**"BN γ=0 支路"所致（γ 实为 1）；真因是 fresh running 统计未校准（var=1 与实际激活方差失配）+ LayerScale α≈0.5 与 conv 链增益衰减，eval 前向激活从 ~0.14 逐级衰减至 1e-9；train 模式下 batch 统计逐层重归一化，激活保持 O(1) | 同权重 train/eval 前向逐模块量级对比：train 全程 O(1)，eval 0.14→6e-3→9.7e-7→7.8e-9 |

## 2. 模型输入尺寸分析（CIFAR-100 分辨率选择）

实测数据（官方 M1 @ num_classes=100，eval 模式，fvcore CPU 计数）：

| 输入 | stage1 | stage2 | stage3 | 最终特征 | FLOPs | 相对 32 |
|---|---|---|---|---|---|---|
| 32×32（CIFAR 原生） | 2×2 | **1×1** | **1×1** | 1×1 | 23.0 MFLOPs | 1.0× |
| 48×48 | 3×3 | 2×2 | 1×1 | 1×1 | 29.7 | 1.3× |
| 64×64 | 4×4 | 2×2 | **1×1** | 1×1 | 34.5 | 1.5× |
| **96×96** | **6×6** | **3×3** | **2×2** | 2×2 | **59.9** | **2.6×** |
| 112×112 | 7×7 | 4×4 | 2×2 | 2×2 | 76.3 | 3.3× |
| 224×224（论文 ImageNet 设定） | 14×14 | 7×7 | 4×4 | 4×4 | 238.1 | 10.4× |

**分析**：
- EfficientViM 的 stem 一次性 16× 下采样，本就是"高分辨率输入 → 低分辨率序列"的设计；stage1/2/3 上的 HSM 序列混合需要非退化的 L（序列长度）才有意义。
- **32×32**：stage2/3 空间 1×1，HSM 退化为无序列混合（L=1 时 softmax/matmul 皆平凡），多尺度融合头 3/4 近乎失效——能训练，但模型表达能力严重受限，且 HSM 消融实验将失去区分度（消融对象本身已退化）。**不建议**。
- **64×64**：stage1 保留 4×4，但 stage2 2×2、stage3 1×1 仍退化。作为"最低成本结构保留"备选。
- **96×96**：三个 stage 空间 6×6/3×3/2×2 全部非退化，FLOPs 仅 59.9M（约为 32 原生的 2.6 倍，仍远低于 ResNet-18@224 的 ~1.8 GFLOPs），MPS 上训练成本可控。**推荐为默认提案**。
- **112×112**：stage1 7×7 与 ImageNet 半分辨率一致，保真更高，成本 76.3M，M1 参数 5.81M 下显存压力仍小。备选。
- 论文未提供 CIFAR 设定（论文仅在 ImageNet-1K/384 评估），此选择属本课题实验设计，**需与数据/训练负责人共同确认**，本模块只要求"尺寸作为参数传入，模型本身尺寸无关"。

### 2.1 分辨率计时实测与最终决议（2026-11-08）

MPS fp32 实测训练步耗时（batch64，SGD，warmup 3 步后计时 15 步取均值，torch 2.8.0）；
外推按 45000 训练样本 / batch64 = **704 步/epoch**，100 epoch × 3 种子：

| 模型 | 32×32 | 64×64 | 96×96 |
|---|---|---|---|
| efficientvim_m1 | 30.0 ms/步 → 1.76 h | 36.5 → **2.14 h** | 51.2 → 3.00 h |
| resnet18 | 16.7 → 0.98 h | 30.5 → **1.79 h** | 62.6 → 3.67 h |
| mobilenet_v3_small | 11.9 → 0.70 h | 16.2 → **0.95 h** | 28.2 → 1.65 h |
| **三模型合计** | 3.4 h | **4.9 h** | 8.3 h |

两个补充观察：
- EfficientViM 步耗时对分辨率**不敏感**（32→96 仅 1.7×；stem 一次 16× 下采样后序列已短），而 ResNet-18 是 3.7×（卷积成本随分辨率超线性增长）——分辨率决策对基线成本的影响远大于对本模型。
- 64×64 下 stage3 虽退化（1×1），但 stage1 4×4 保留了 HSM 的主要序列混合；α/β 消融的主要作用点（HSM 模块本身）仍在非退化区间，消融区分度可保。

**决议：输入分辨率取 64×64。** 依据：① 计时显示 96×96 三模型合计 8.3 h 是 64×64（4.9 h）的 1.7 倍，且 ResNet-18 在 96×96 下单项即超 EfficientViM，对比实验瓶颈从本模型转移到基线；② 数据模块（src/data）默认与待定清单只含 32/64，64×64 是与队友**零代码改动**的交集选项（32×32 会令 HSM/消融退化，见上）；③ FLOPs 34.5M 仍远低于 ResNet-18@224。96×96 保留为"若 64×64 结果不佳且时间充裕"的备选（成本 8.3 h 亦可承受）。

## 3. 统一模型接口设计

```python
# src/models/model_factory.py
def build_model(
    model_name: str,           # "efficientvim_m1" | "resnet18" | "mobilenetv3_small"
    num_classes: int = 100,
    pretrained: bool = False,  # 仅对 torchvision 基线有意义；EfficientViM 恒从零训练
    hsm_mode: str = "hsm",     # EfficientViM 消融开关，见 §4.3
    **kwargs,                  # 透传（embed_dim/depths/state_dim 等，便于 M2-M4 与实验扩展）
) -> torch.nn.Module:
    ...
```

- **约定**：输入 `[B, 3, H, W]`（H=W，正方形），输出 `[B, num_classes]` logits；`num_classes=100` 走默认。
- **EfficientViM 构建方式**：直接实例化 `src.models.efficientvim.EfficientViM_M1(num_classes=100)`，**不走 timm 注册表**。理由：与基线解耦、避开 0.5.4 注册表大小写与路径问题、便于加消融参数；官方入口 `create_model` 仅保留在测试垫片中用于等价性对比。
- **基线选择**：`torchvision.models.resnet18 / mobilenet_v3_small`（已安装、无新增依赖、API 稳定），`num_classes=100` 直接替换分类头，`weights=None`（从零训练）。timm 0.5.4 也含这两模型，但 torchvision 与 timm 训练组件（Mixup/损失/调度器）无耦合，风险更低。
- **pretrained 待定项**：基线是否用 ImageNet 预训练权重属实验设计，不擅自决定（当前签名预留 `pretrained` 参数，默认 False；若启用需要联网下载权重，CIFAR-100 对比实验通常从零训练更公平）。

## 4. 文件与模块职责

```
src/models/
├── __init__.py          # 导出 build_model
├── efficientvim.py      # 适配版 EfficientViM（与官方唯一差异见下）
└── model_factory.py     # build_model 统一入口 + torchvision 基线封装
tests/
├── conftest.py          # sys.path 注入 official/classification + timm.layers 运行时别名垫片（复用冒烟验证方案，不改任何文件）
└── test_efficientvim.py # §5 测试用例
```

### 4.1 `efficientvim.py` 与官方的差异清单（第二阶段实现版：4 处，其余逐行等价）

1. `trunc_normal_` / `SqueezeExcite` 的 import 路径：`timm.layers` → `timm.models.layers`（2 行）。
2. 移除顶层 `from fvcore.nn import flop_count` 与 `flops()` 方法（CUDA 硬编码 + 不属模型职责）。
3. 新增消融参数 `hsm_mode`（见 §4.3），默认 `"hsm"` 时**与官方行为逐位一致**；
   β 方案落地为 `hsm_mode="uniform_state"`（统一 state_dim，默认 9，可经 `uniform_state_dim` kwarg 覆盖）；
   α 方案落地为 `hsm_mode="none"`（不构建 HSMSSD，LayerScale 仍 4 支路，
   融合头改以 stage 输出特征作为输入——保证参数量差恰好等于 HSMSSD 参数量，供 T10 自动核算）。
4. 移除 `@register_model` 装饰器与 `from timm.models import register_model`：按 §3 约定直接实例化构建，
   避免与官方模型在同一 timm 注册表中的同名条目冲突（T7 等价性测试需在同一进程内同时构建两版模型）。

> 注：官方 `models/utils.py` 的基础层（LayerNorm/ConvLayer/FFN/Stem/PatchMerging）已并入
> `src/models/efficientvim.py` 单文件（按 §4 三文件结构），类名与属性名不变，state_dict 键名不受影响。

### 4.2 职责边界（不动队友模块）

- 本模块不做：数据集/增强（src/data，队友）、FLOPs/准确率/内存统计（src/evaluation，队友）、训练循环（src/engine，后续任务）。
- 提供约定：模型是标准 `nn.Module`（无设备假设、无 CUDA 调用、无内置统计），evaluation 可对其做任意外部计数。

### 4.3 HSM 消融开关设计（**三选一，需你确认**）

| 方案 | 语义 | 实现要点 | 适用性 |
|---|---|---|---|
| **α（推荐）`hsm_mode="none"`** | 去掉 HSM 混合器：block 只保留 DWConv→LN→DWConv→FFN（LayerScale 仍 4 支路，mixer 支路恒零） | mixer 替换为 `None` 跳过；参数量下降可量化 | 问题定义最清晰："HSM 对 CIFAR-100 的贡献"；改动最小、最可解释 |
| β `hsm_mode="uniform_state"` | 去层级化：三 stage 统一 state_dim（如全 9 或全 49） | 传参即可，几乎零代码 | 检验"层级状态设计"本身 |
| γ `hsm_mode="dwconv"` | HSMSSD → 同位置 DWConv3×3 token mixer（复杂度近似的非 SSM 基线） | 新增小模块，约 20 行 | 检验"SSD vs 卷积混合" |

方案 α+β 可组合（消融实验矩阵），γ 工作量更大。默认实现 α，β 视需要加参数。

## 5. 测试用例及验收标准（第二阶段实现后执行，`pytest tests/`）

| # | 用例 | 验收标准 |
|---|---|---|
| T1 | 模型创建 | `build_model("efficientvim_m1")` 成功；M2/M3/M4 可构建；非法 `model_name` 报 `ValueError` |
| T2 | 输入输出形状 | `[2,3,96,96]`→`[2,100]`；`[2,3,64,64]`、`[2,3,224,224]` 同样正确 |
| T3 | CPU 前向 | 输出有限（无 NaN/Inf）；eval 模式两次前向结果确定一致 |
| T4 | MPS 前向 | 同输入在 mps 设备上成功；`torch.mps.synchronize()` 后无错误（skipif 无 MPS） |
| T5 | 反向传播 | CE loss.backward() 后：所有可训练参数梯度非 None 的比例 > 98%；梯度范数有限；LayerScale `alpha` 与融合 `weights` 均有梯度 |
| T6 | 参数量 | 与官方模型（经垫片构建）**逐张量键名与形状完全一致**，总参数量差 = 0 |
| T7 | **等价性（核心）** | 同一随机种子初始化下，适配版与官方版 CPU 输出 `torch.allclose(atol=1e-6)`；官方 state_dict 能 `strict=True` 载入适配版 |
| T8 | 保存/加载 | `torch.save(state_dict)` → 新实例 `load_state_dict(strict=True)` → 同输入输出逐位一致 |
| T9 | CPU/MPS 一致性 | 模型经短暂 warmup（30 步 SGD）脱离初始化退化区后，两设备输出 `allclose(atol=1e-3)`（修订说明见 §6 风险表第 1 行） |
| T10 | 消融模式 | `hsm_mode="none"` 可构建/前向/反向；参数量 < 完整版且差值等于 HSMSSD 参数量（自动核算） |
| T11 | 基线 | `build_model("resnet18")`、`("mobilenetv3_small")` 构建并前向 `[2,3,96,96]`→`[2,100]` |

**总验收**：pytest 全绿；`git diff official/` 为空；requirements.txt 未变；MPS 用例在本机通过。

## 6. 可能存在的技术风险

| 风险 | 等级 | 缓解 |
|---|---|---|
| **初始化态下 CPU/MPS 输出发散（第二阶段实测，机制第三阶段修正，见 §1.7）**：eval 模式下 fresh running 统计未校准，激活衰减至 1e-9 后 LN 归一化把 ULP 级设备舍入差放大为 ~10% 相对差（官方模型同条件完全一样，非适配引入）；消融 α 模型逐位一致；**训练后两设备逐位一致（maxdiff=0）** | 中 | T9 采用 warmup 后比较（atol=1e-3，实测 maxdiff=0）；训练全程单设备运行，指标一致性不受影响 |
| **极小批量下 BN γ 预热不稳（第三/四阶段实测）**：初始化态 BN γ 梯度噪声大（batch=2 单步 grad 最高 ~2.4e3，个别种子可达 3.4e7），lr=0.02 两步内 γ 可被推至 60–220，train 激活膨胀使 running_var 失真（1e3–2e6）；train 前向因 LN1D/LN2D 兜底 loss 看似正常（~4.6），eval 前向则统计失配逐级放大至 fp32 溢出 NaN。**CPU 与 MPS 皆可复现，非设备缺陷**。边界刻画（第四阶段补测）：失稳**不由 lr 主导**——batch2 下任何非零 lr（1e-4~2e-2）都有个别种子非有限；稳定轴是**批量大小** | 中 | 边界已由 tests/test_fit.py 稳定性节双测试锁定（batch2/4样本 lr=0.02：7/8 种子非有限；batch4/8样本 同 lr：8/8 全稳定）；正式 CIFAR 训练 batch≥64 预计大幅缓和（留待训练阶段复核） |
| 小分辨率语义退化（§2） | 高（若选 32/64） | 已决议 64×64（§2.1 计时留档）：stage1 4×4 保住 HSM 主要混合；96×96 保留为备选 |
| train 模式 BN 在空间 1×1 + batch=1 崩溃（已实测） | 中 | 训练框架保证 batch≥2（写入 engine 约束）；测试覆盖 |
| CPU/MPS 数值不一致（浮点实现差异，非 bug） | 低 | T9 用 1e-3 容差；训练指标以同设备为准 |
| 移除 `flops()` 后 FLOPs 统计职责转移 | 低 | 已验证 fvcore 可外部计数；接口约定写入 §4.2，与队友对齐 |
| 官方 ImageNet 预训练权重（若未来想用）与 CIFAR 头形状不匹配 | 低 | 本项目从零训练不涉及；如需则 strict=False 载入主干（待定项，不擅自决定） |
| timm 0.5.4 老版本与未来包升级冲突 | 低 | 已 pin；模型适配后对 timm 的依赖仅剩 `trunc_normal_`/`SqueezeExcite` 两处，未来可进一步内置化 |
| torchvision 基线与 timm 训练组件混用 | 低 | Mixup/损失/调度器与模型来源无关，已实测兼容 |

---

## 7. 第二阶段实现结果（2026-11-05）

已确认决策：① 输入分辨率 **96×96**（→ 2026-11-08 修订为 **64×64**，见 §2.1 计时决议）；② 消融 **α + β**（`hsm_mode="none"` / `"uniform_state"`）；③ 基线**全从零训练**。

| 交付物 | 内容 |
|---|---|
| `src/models/efficientvim.py` | 适配版模型（差异清单 §4.1 共 4 处，其余与官方逐行等价） |
| `src/models/model_factory.py` | `build_model` 统一入口（efficientvim_m1–m4 / resnet18 / mobilenetv3_small） |
| `src/models/__init__.py` | 导出 `build_model` 与模型类 |
| `tests/conftest.py` | sys.path 注入 + timm.layers 运行时别名垫片（不修改任何文件） |
| `tests/test_efficientvim.py` | T1–T11 验收用例（18 个测试函数） |

**验收结果**：`pytest tests/` **18/18 通过**（14.2s，含 MPS 用例，本机 macOS 14.6 arm64）；`git diff official/` 为空；`requirements.txt` 未变。核心等价性（T7）：同种子初始化适配版与官方版输出 `allclose(atol=1e-6)` 通过，官方 state_dict 可 `strict=True` 载入适配版。消融核算（T10）：α 模式参数量差**恰好等于** HSMSSD 参数总量。

**T9 判据修订**（原判据 atol=1e-3 在初始化态不可达，实测依据见 §6 风险表）：warmup 30 步后比较，实测 CPU/MPS maxdiff=0。
