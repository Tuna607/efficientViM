![](figures/cover_logo.jpeg)

**《深度学习》课程项目报告**

|  |  |
|:---|:---|
| **题 目：** | 《EfficientViM: Efficient Vision Mamba with Hidden State Mixer based State Space Duality》论文复现报告 |
| **小组成员：** | 202425330212-蒋青妤 202425330213-刘钰希 |
| **专业班级：** | 24数科2班 |
| **指导老师：** | 蓝连涛 |
| **开课时间：** | 2026-2027-1 |

**评分：**

**评语：**

# 摘要

本文在 CIFAR-100 数据集（统一上采样至 64×64）上复现了高效视觉骨干网络
EfficientViM-M1，并在同一套训练协议下与 ResNet-18、MobileNetV3-Small
两个卷积基线进行对照，同时以两组单变量消融检验其核心设计 HSM（Hidden
State Mixer）与层级 state 配置的实际作用。全部实验共用 seed=42 划定的
10% 验证集、AdamW 优化器、cosine 退火调度，并以 42/2024/2025
三个随机种子重复。结果表明：（1）EfficientViM-M1 的测试 Top-1 为 49.87 ±
0.60%，低于 ResNet-18 的 54.47 ± 0.68%，高于 MobileNetV3-Small 的 46.49
± 1.56%，但其参数量仅为 ResNet-18 的 52%、FLOPs 仅为 23%；（2）去掉 HSM
后准确率升至 53.17 ± 0.14%（+3.30 pp），且参数量、FLOPs
与推理延迟同时下降，说明在 64×64 小分辨率下 HSM 是负增益；将三个 stage
的 state 统一为 9/9/9 后与完整版无显著差异，说明层级 state
设计不是瓶颈；（3）参数量、FLOPs、单张延迟与批量吞吐给出四种彼此不一致的效率排序，FLOPs
不能单独作为端侧效率的证据。本文进一步指出弱数据增强导致的重度过拟合与输入分辨率约束，是上述结论成立的主要边界条件。

**关键词**：EfficientViM；状态空间模型；CIFAR-100；消融实验；效率评测；模型复现

# 目录

（终稿在 Word 中以“引用 → 目录”插入自动目录并更新页码；此处先列章节）

摘要；第 1 章 绪论；第 2 章 相关工作；第 3 章 EfficientViM 方法；第 4 章
实验设置；第 5 章 实验结果与分析；第 6 章 局限性与未来工作；第 7 章
结论；参考文献；附录 A 实验记录与问题清单；附录 B 复现说明；附录 C
分工与 AI 使用声明

# **第 1 章 绪论**

## **1.1 研究背景与意义**

图像分类模型的落地长期受制于算力预算：精度更高的骨干往往参数与计算量成倍增长，难以部署到手机、嵌入式设备与边缘服务器。以
CIFAR-100 这类 100 类细粒度任务为例，ResNet-18[1] 可取得约 54% 的
Top-1，但需要 11.2 M 参数与 296 M FLOPs；轻量模型 MobileNetV3-Small[2]
把成本压到 1.6 M 参数、11 M FLOPs，精度随之降到
46%。如何在不显著损失精度的前提下压缩成本，是高效视觉识别方向的核心问题。

近年出现了两条主要技术路线：一是以 MobileNet
系列为代表的轻量化卷积设计（深度可分离卷积、通道注意力、神经架构搜索）[2,5]；二是把
Transformer 的自注意力替换为线性复杂度的状态空间模型（SSM），代表工作如
Vision Mamba[3] 与本文复现的 EfficientViM[4]。后者声称在 ImageNet 上以更低的
FLOPs 取得与卷积网络相当甚至更好的精度。但这些结论大多建立在 224×224
高分辨率与大算力预算之上，**在小分辨率、小预算的课程级设置下是否仍然成立，缺乏独立验证**。本文即以复现加对照实验的方式回答这一问题，并特别关注“高效”这一定性描述在不同度量口径下是否一致。

## **1.2 国内外研究现状**

轻量化卷积、高效视觉 Transformer 与视觉状态空间模型三条路线的代表工作、
核心手段与局限在第 2 章按方法思想分别梳理。与本文最相关的两点现状是：
已有工作普遍缺少“统一协议下的横向对照”与“多口径效率评测”；EfficientViM[4]
的 HSM 设计在空间序列极短时的有效性亦缺乏独立检验，本文以对照实验与
消融补上这一空档。

## **1.3 本文主要工作与贡献**

1.  **完成 EfficientViM-M1
    的独立复现**：在官方代码基础上完成环境适配、统一训练框架（device
    适配 + checkpoint 机制）与 64×64
    输入的改造，产出可复现的配置与训练脚本。

2.  **建立统一对照协议**：三个模型、五组实验共用同一份数据划分（seed=42
    划 10%
    验证）、同一套增强与优化器配置，除模型与训练预算外逐字段一致，使比较具备单变量性质；每组以
    3 个随机种子重复，报告均值 ± 样本标准差与配对差值。

3.  **发现 HSM 在小分辨率下的负增益**：两组消融显示去掉 HSM 后精度提升
    3.30 pp 且三项成本同时下降，将三 stage 的 state 统一为 9/9/9
    则无显著变化，据此给出“HSM 在 64×64 下退化、层级 state
    不是瓶颈”的判断，并说明其边界条件。

4.  **给出多口径效率评测**：同时报告参数量、FLOPs、单张延迟与批量吞吐，指出四者排序不一致，说明仅用
    FLOPs 论证端侧高效是不充分的。

## **1.4 论文组织结构**

全文共 7 章。第 1 章交代背景与贡献；第 2
章综述相关工作并说明基线选择；第 3 章拆解 EfficientViM 的总体结构、SSD
与 HSM，并给出复杂度分析与复现细节；第 4
章说明数据集、训练协议与评价口径；第 5
章报告主实验、消融、效率、逐类与过拟合诊断的结果；第 6
章讨论局限；第 7 章总结。附录 A 给出 15 组实验的逐种子记录与问题清单，
附录 B 给出复现说明与环境版本，附录 C 给出分工与 AI 使用声明。

# **第 2 章 相关工作**

## **2.1 轻量化卷积网络**

ResNet[1] 以残差连接确立了深层 CNN 的稳定训练范式，至今仍是分类任务的
常用对照；MobileNet 系列以深度可分离卷积大幅压缩计算量——MobileNetV2[5]
用倒残差与线性瓶颈改进移动端精度-效率折中，MobileNetV3[2] 进一步结合
神经结构搜索、SE 通道注意力[6] 与 h-swish 激活把折中推进一步。这些方法的
共同思路是把标准卷积分解为“逐通道 + 逐点”，代价是算术强度低、访存受限；
二者均以局部卷积堆叠建模，感受野的增长依赖深度堆叠，无显式的全局序列
混合器。

## **2.2 高效视觉 Transformer 与状态空间模型**

Transformer 的自注意力[7] 将图像切分为 patch 序列后建模全局依赖：ViT[8]
在大规模预训练下性能突出，但注意力对 token 数的二次开销限制了其在小数据、
低分辨率场景的可用性；Swin[9] 等层级式变体以窗口注意力降低复杂度，并确立
了 PatchMerging 式逐级下采样的层级范式。

状态空间模型（SSM）是另一条线性复杂度路线：S4[10] 将连续状态空间方程
离散化，以固定隐状态实现长序列的线性建模；Mamba[11] 引入输入相关的选择
机制与硬件感知扫描，成为序列任务的强基线；Vision Mamba（Vim）[3] 将其
迁移至图像，把 patch 序列交由双向 SSM 建模。EfficientViM[4] 与之同源，
但以“每 stage 固定 N 维隐状态”的受限设计替代逐 token 的状态传递，将序列
混合压缩为单次矩阵乘与回投影（HSM-SSD），并以多尺度隐状态融合头替代
末端池化分类。HSM 试图解决的问题是序列混合的效率——它把 SSD 层中开销
最大的输入序列投影改为在压缩隐状态内完成通道混合，从而进一步降低计算
成本；该设计意图在 64×64 短序列下是否兑现，由第 5.2 节的消融回答。
LayerScale[12] 在残差支路上乘以逐通道可学小系数以稳定深网络训练，
EfficientViM Block 将其推广为 sigmoid 门控形式（第 3.2 节）。

## **2.3 基线选择依据与对比**

本文选 ResNet-18 作“同量级强基线”（结构稳定、社区复现充分），
MobileNetV3-Small 作“同代轻量代表”（参数量与 EfficientViM-M1 差一个
量级但常被作为端侧对照）。三者的基本属性见表 2-1。

表 2-1　三个对照模型的基本属性

| **模型** | **年份/出处** | **核心算子** | **参数量（本文 100 类口径）** | **ImageNet Top-1（背景参考）** | **本文是否预训练** |
|----|----|----|----|----|----|
| ResNet-18 | CVPR 2016[1] | 残差卷积 | 11.23 M | 69.8%（torchvision 权重） | 否，从零训练 |
| MobileNetV3-Small | ICCV 2019[2] | 深度可分离卷积 + SE + NAS | 1.62 M | 67.7%（torchvision 权重） | 否，从零训练 |
| EfficientViM-M1 | CVPR 2025[4] | DWConv + HSM-SSD | 5.81 M | 72.9%（官方 README，224px / 300ep / 1000 类） | 否，从零训练 |

注：ImageNet 数字仅为背景参考（分辨率 224×224、1000 类、口径与本文
不同），**不得与第 5 章 CIFAR-100@64×64 的结果并列比较**；本文全部模型
均从零训练。EfficientViM-M1 官方 6.7 M 参数对应 1000 类分类头，本文
100 类重建分类头后为 5.81 M。

与主论文的关系：本项目不改动模型前向数学，仅做运行环境适配（3.5
节）；与基线的关系：三个模型共享数据划分、增强、记录与复核协议，差异
仅在骨干结构与参数规模（第 4 章）。

# **第 3 章 EfficientViM 方法**

## **3.1 总体架构**

EfficientViM 是面向高效率视觉识别的层级式视觉状态空间模型，其核心思想
是把每个 stage 的空间特征展平为 token 序列，用隐状态长度受限的状态空间
混合器（HSM-SSD）建模全局依赖，并将各 stage 的隐状态汇聚到分类头。
图 3-1 给出本文复现的整体结构。

![图 3-1　EfficientViM 整体结构（本文输入 64×64）](figures/fig1_overview.png)

模型入口为 Stem：四个 3×3 卷积（步长 2，BN+SiLU，末层无激活）将输入
3×64×64 逐级下采样至 128×4×4，共 16 倍降采样。随后接三个 stage，每个
stage 含 2 个 EfficientViM Block，通道宽分别为 128/256/512；相邻 stage
之间由 PatchMerging（沿自 Swin[9] 的层级范式）完成空间减半与升维：1×1
卷积升维 → 3×3 深度卷积步长 2 → squeeze-and-excite[6] → 1×1 卷积降维，
附两条残差深度支路。因此本文 64×64 输入下的空间分辨率演进为：Stem 内
64→32→16→8→4（128×4×4），stage1 保持 4×4，第一次 PatchMerging 后
stage2 为 2×2，第二次 PatchMerging 后 stage3 为 1×1。与 ResNet /
MobileNet 以步长卷积分散下采样不同，EfficientViM 把降采样集中在 Stem
与 stage 之间，从而让每个 stage 内部维持固定分辨率以做序列混合。

与多数 Vision Transformer 逐层输出单路特征不同，EfficientViM 的每个
Block 在做序列混合的同时输出一个 N 维隐状态 h；分类头采用**多尺度隐状态
融合**：三个 stage 的隐状态与末层输出各经层归一化与全局平均池化，映射为
100 类 logits，以可学习的 softmax 权重 w₁…w₄ 加权求和得到最终输出。本文
复现的 M1 变体含 5.81M 参数，64×64 输入下计算量 68.5 MFLOPs（2×MAC
口径，见 3.4）。

## **3.2 EfficientViM Block：四条门控支路**

每个 Block 含四条门控支路。记可学门参数 αᵢ∈R^d（初始化 1e-4），前向
计算为：

- x ← (1−α₀)⊙x + α₀⊙DWConv₁(x)　（3×3 深度卷积，BN）
- x ← (1−α₁)⊙x + α₁⊙HSMSSD(LN(x))　（序列混合，同时输出隐状态 h）
- x ← (1−α₂)⊙x + α₂⊙DWConv₂(x)
- x ← (1−α₃)⊙x + α₃⊙FFN(x)　（1×1 卷积升维 4 倍再降回，BN）

其中 αᵢ = σ(αᵢ^param)（sigmoid 门控 LayerScale[12]），FFN 内部为
Conv1×1–BN–SiLU–Conv1×1。该设计使每条支路均可学地在“恒等”与“变换”之间
插值；第 5.2 节的消融 α 即移除第二条支路的 HSMSSD，其余三条支路保持
不变。

## **3.3 HSM-SSD 隐藏状态混合器**

HSM-SSD 的计算流程见图 3-2。标准 SSD 层的运行时开销主要由对输入序列的
线性投影主导；HSM-SSD 的做法是把通道混合搬进压缩后的隐状态内完成。记某
stage 经层归一化后的 token 序列为 X∈R^{d×L}，L=H×H 为空间 token 数，N
为隐状态维。首先由 1×1 卷积投影出 B, C, Δ∈R^{N×L} 三组序列（经 3×3
深度卷积做局部平滑后按通道切分）；可学衰减参数 A_p∈R^N 与 Δ 相加后沿
序列维 softmax 得到逐位置的衰减门

　　Â = softmax_L(Δ + A_p)，　Â∈R^{N×L}　　（式 3-1）

随后将输入压缩为 N 维隐状态并回投影：

　　h = X·(Â⊙B)ᵀ ∈ R^{d×N}　（状态压缩）　　（式 3-2）

　　g = h⊙SiLU(W_z h) + h⊙D　（门控，W_z 投影至 d 维，D 为可学标量）　　（式 3-3）

　　y = W_out(g)·C ∈ R^{d×L}　（回投影到 token 序列）　　（式 3-4）

![图 3-2　HSM-SSD 模块计算流程](figures/fig2_hsmssd.png)

三个 stage 的状态维 N 取 49/25/9（即 7²/5²/3²），随空间分辨率下降而
收窄；stage1 空间 token 数最多（16 个），以最大状态保留空间细节，深层
语义聚合后以最小状态换效率。该设计的实际贡献由消融实验裁定（5.2 节）：
去除层级化（三 stage 统一 N=9）对精度影响有限，而整个移除 HSMSSD 反而
提升精度，故层级状态设计并非本文设定下的精度瓶颈。

## **3.4 复杂度分析**

按模块汇总的复杂度与第 5.3 节实测值对齐如下：全模型 5.81 M 参数、
68.5 MFLOPs（64×64 单张前向，torch.utils.flop_counter 统计，仅计
conv / matmul / bmm / sdpa，按 2×MAC 折算，含分类头）。其中 HSM 部分
实测占 1.022 M 参数（全模型 17.6%）：消融 α（整体移除 HSMSSD）后参数
降至 4.79 M、FLOPs 降至 34.3 MFLOPs，即 HSM 贡献约一半计算量；消融 β
（state 统一为 9/9/9）后参数 5.76 M、FLOPs 51.6 MFLOPs。理论统计与
实测口径一致（均含分类头、含 bias）；与论文在 ImageNet 224×224 上
报告的 239 MFLOPs[4] 不可直接比较——分辨率与算子覆盖口径均不同，本文
数字只用于内部排序。

## **3.5 复现适配与实现细节**

训练目标为交叉熵损失（无标签平滑）：L = −(1/B)Σᵢ log p_{yᵢ}(xᵢ)，p 为
softmax 融合头的类别后验；优化器为 AdamW[13]，完整协议见第 4.3 节。

本文基于官方代码（MIT License，commit 304340c）构建适配版
`src/models/efficientvim.py`，与官方的差异共 4 处，均不影响前向数学：
（1-2）`trunc_normal_` 与 `SqueezeExcite` 的 import 路径由 `timm.layers`
改为 `timm.models.layers`，以兼容锁定的 timm 0.5.4（官方 requirements
与官方代码自相矛盾：`timm.layers` 需 timm ≥ 0.6.13，实测 0.5.4 无此
模块）；（3）剥离顶层 fvcore 依赖与 `flops()` 方法（其内部硬编码 CUDA
调用），FLOPs 统计改由外部脚本以 torch 原生计数器完成；（4）新增消融
开关参数 `hsm_mode`（“hsm”/“none”/“uniform_state”），默认值下与官方
模型逐位一致（同种子输出 allclose atol=1e-6，官方 state_dict 可 strict
载入，验收测试 T7/T10）。环境适配的关键决策：本机 macOS 14.6 上
torch 2.15 的 MPS 后端对“3D matmul × 转置非连续操作数”（即 HSMSSD 的
`x @ AB.transpose(-2,-1)` 模式）原生崩溃，降级 torch 2.8.0 后 6/6 探针
通过；训练采用 fp32（AMP 关闭，可复现性优先）。checkpoint 按验证集 loss 最低保存（`best.pt`，模型选择规则见 4.3 节），训练器同时支持断点续训快照 `last.pt`（含优化器/调度器/三类随机状态）与 `patience` 早停（正式实验均未启用，固定预算 + val loss 选模口径不变）；不改动模型结构的 64×64 输入改造由数据侧双线性
上采样完成（4.2 节）。

与两个卷积基线的结构差异：ResNet-18 与 MobileNetV3-Small 均以局部卷积
堆叠建模，无序列混合器与隐状态融合头；EfficientViM 则以 HSM-SSD 做全局
序列混合、以多尺度隐状态融合做分类。三者的参数量（11.23M/1.62M/5.81M）
与计算量（296.2/11.2/68.5 MFLOPs）差异使“成本-精度折中”与“效率排序”
两组问题可被检验。

# **第 4 章 实验设置**

## **4.1 数据集与划分**

采用 CIFAR-100[14]：50 000 张训练图、10 000 张测试图，100 类各 500 / 100
张，类别均衡。为控制变量，全部模型与全部消融共用一份固定划分：以 seed=42
从训练集随机划出 10%（5 000 张）作为验证集，其余 45 000
张用于训练，测试集只在最终评测时使用一次。划分索引已落盘（experiments/splits）并提交入库，任何人重跑都得到同一份划分，从而排除“划分不同导致的精度差异”这一常见混淆因素。

输入分辨率统一取 64×64，而非数据集原生的 32×32。依据是训练耗时实测：在
Apple MPS 上完成“3 模型 × 3 种子”的全部训练，64×64 约需 4.9 h，96×96
约需 8.3 h；而 32×32 会使 EfficientViM 在 stage2/3 的空间分辨率退化到
1×1，其层级设计无从发挥。在课程算力约束下，64×64 是“能跑完全部 15
组实验”与“保留模型结构意义”之间的折中。

## **4.2 数据预处理与数据增强**

训练侧：将 32×32 原图双线性上采样至 64×64，再做 RandomCrop(64,
padding=4) 与 RandomHorizontalFlip，最后按 CIFAR-100 通道均值 (0.5071,
0.4867, 0.4408) 与标准差 (0.2675, 0.2565, 0.2761)
归一化。验证与测试侧只做上采样与归一化，不含任何随机变换。

增强配方刻意保持最小：**未使用 Mixup、CutMix 与 label
smoothing**（系数均为
0）。这一决定使三个模型在同一正则强度下比较，但也直接导致第 5.5
节观察到的重度过拟合，其后果在第 6 章作为共同局限讨论。

## **4.3 训练协议与超参数**

除“模型”与“训练预算”两项外，三个模型与两组消融的其余超参逐字段一致；实现上由同一份配置模板派生，差异字段可在
configs/\*.yaml 中逐项对比（附录 B 给出 5 份配置的路径）。表 4-1
汇总统一协议。

表 4-1　统一训练协议

| **项目** | **设置** |
|----|----|
| 优化器 | AdamW，β = (0.9, 0.999)，eps = 1e-8 |
| 学习率 | EfficientViM-M1：2e-3（官方骨架）；ResNet-18 / MobileNetV3-Small：1e-3 |
| 权重衰减 | 0.05（三个模型相同） |
| 学习率调度 | cosine 退火 + 线性 warmup 5 epoch（EfficientViM：2e-6 → 峰值 2e-3 → 下限 2e-5；基线：1e-6 → 1e-3 → 5e-5） |
| batch size | 128 |
| 训练轮数 | EfficientViM-M1：100；两个基线：150 |
| 标签平滑 | 0.0 |
| 数值精度 | fp32（不开 AMP，优先可复现性） |
| 随机种子 | 42 / 2024 / 2025（每组 3 次独立训练） |
| 模型选择 | 取验证集 loss 最低的 epoch 保存，测试集只评一次 |
| 硬件 | Apple MPS（训练）；x86 CPU 4 线程（延迟/吞吐测量） |

以下两点需显式说明，以免被误读为协议不公：

1.  **训练轮数不等（100 vs 150）**。EfficientViM 的官方配置为 300
    epoch，按其与课程算力的比例裁剪至 100；两个基线取预算上限
    150。该差异对 EfficientViM 略不利。但第 5.2 节的消融在同一 100 epoch
    预算下完成，去掉 HSM 后精度反而提升 3.30
    pp，说明本文的消融结论不受轮数差异影响；主实验的 4.60 pp
    差距中可能含少量预算因素，已在第 6 章列为局限。

2.  **学习率不同（2e-3 vs 1e-3）**。EfficientViM 沿用官方 ImageNet
    骨架的超参，若强行与基线拉平反而偏离其推荐配置，也不能代表其真实能力。为排除“仅因学习率造成的偶然”，对基线另做了学习率抽查，未观察到排序反转。

## **4.4 评价指标与统计口径**

主指标为测试集 Top-1 准确率，辅以 Top-5。逐类准确率取 100
类的算术平均；因 CIFAR-100 类别均衡，该值应等于
Top-1，本文用它作为统计口径的一致性检验（15 组全部通过）。

报告值一律为 3 个种子的均值 ±
**样本标准差**（ddof=1），并同时给出种子间极差以反映稳定性。跨模型、跨消融的比较使用**同种子配对差值**：先在第
i 个种子上算差值，再对 3
个差值取均值，避免把种子波动误读为方法效应。当某组标准差明显偏大时（如
MobileNetV3-Small），只报单点会严重误导，这一点在 5.1 节展开。

## **4.5 效率评测口径**

“高效”必须落到可复核的量上，本文给出四个口径并分别固定测法：

- **参数量**：sum(p.numel()) 全模型统计（含分类头），并与 record.yaml
  中独立记录的值交叉校验，两者一致才采用。

- **FLOPs**：用 torch.utils.flop_counter 统计 64×64 单张前向，只计 conv
  / matmul / bmm / sdpa，按 2×MAC 折算。该口径与论文在 ImageNet 224×224
  上报告的数字不可直接比较，只用于本文内部排序。

- **单张延迟**：CPU 4 线程、单进程独占，预热 50 次后计时 50 次、进程内
  重复 3 轮，并顺序跑 3 个独立进程取各轮中位数的中位数（既抑制调度抖动，
  也抑制进程间漂移；本轮 batch-1 的进程间极差 ≤ 0.49 ms）；另在 MPS 上按
  “warmup 50 次、每次计时前执行 torch.mps.synchronize、计时 50 次取中位”
  的同协议复测（5.3 节）。

- **批量吞吐**：同一后端下 batch=64 的 img/s。

延迟与吞吐主口径在 CPU 上测量，属相对比较，不代表手机端绝对值；MPS
侧延迟已有同协议复测口径，但显存峰值因 MPS 无查询接口未报告（见第 6 章）。

## **4.6 实验环境与可复现性**

训练与评测在两台机器上完成：① MacBook（Apple Silicon，MPS 后端，
fp32）负责全部训练与 MPS 延迟复测，环境为 Python 3.11.18、PyTorch
2.8.0[15]、torchvision 0.23.0、timm 0.5.4；② x86 Windows（CPU 4 线程）
负责 CPU 延迟与吞吐测量（PyTorch 2.14.1、Python 3.10）。每组实验固定
随机种子并记录 git
commit，配置、命令行、环境版本随产物一同入库（experiments/runs/\<run_id\>/record.yaml）。全部
15 组产物包含 4 个基础文件：log.csv（逐 epoch
损失与准确率）、metrics_test.json（测试指标与逐类准确率）、bn_gamma_stats.json（BN
层 γ 统计）、record.yaml（配置与结果摘要）；另有两份评估产物
confusion_matrix.json（混淆矩阵计数与行归一化）与
error_cases.json（全量误分类样本及置信度），由 scripts/dump_eval_artifacts.py
从本地 best.pt 重新推理生成（见附录 A 问题 4）。训练权重（best.pt，单组约 20
MB）因体积原因未入库。

# **第 5 章 实验结果与分析**

本章依次回答第 1 章提出的三个问题：Q1 同协议下 EfficientViM
能否超过同量级 CNN；Q2 其核心设计 HSM 在小分辨率下是否仍然有效；Q3
“高效”是否在参数量、FLOPs、单张延迟与批量吞吐四个口径上一致。

## **5.1 主实验：精度无优势，成本优势明显**

表 5-1 给出三个模型在统一协议下的测试结果（3 种子均值 ± 样本标准差）。

表 5-1　主实验结果（CIFAR-100 / 64×64）

| **模型** | **参数量 (M)** | **FLOPs (M)** | **Top-1 (%)** | **Top-5 (%)** | **轮数** | **训练总时长 (min)** |
|----|----|----|----|----|----|----|
| ResNet-18 | 11.23 | 296.2 | **54.47 ± 0.68** | 82.42 ± 0.41 | 150 | 72.6 |
| EfficientViM-M1 | 5.81 | 68.5 | 49.87 ± 0.60 | 78.75 ± 0.61 | 100 | 55.7 |
| MobileNetV3-Small | 1.62 | 11.2 | 46.49 ± 1.56 | 76.86 ± 1.40 | 150 | 51.3 |

回答 Q1：**否**。EfficientViM-M1 比 ResNet-18 低 4.60 pp，仅比
MobileNetV3-Small 高 3.38
pp。三个模型的精度排序与参数量排序完全一致（11.23 \> 5.81 \> 1.62 M 对应
54.47 \> 49.87 \>
46.49%），说明在本任务上**精度主要由容量决定**，改用状态空间架构没有带来额外增益。

三组的种子间极差分别为 1.34 / 1.11 / 2.83 pp。MobileNetV3-Small
波动最大（45.45～48.28%），若只报单次结果，可能给出 45.5% 或 48.3%
这类偏差 3 pp 的结论——这也是本文坚持报告均值 ± 标准差与逐种子明细（附录
A）的原因。

成本一侧结论相反：EfficientViM-M1 的参数只有 ResNet-18 的 52%，FLOPs
只有 23%，训练总时长少 23%。即“用 4.60 pp
精度换一半参数与四分之三计算量”。这一交换是否划算取决于部署约束，5.3
节给出更细的成本证据。

![图 5-1　训练曲线（三模型，均值线 + 种子极差带）](../experiments/figures/fig1_training_curves.png)

![图 5-2　准确率–参数量散点（5 条件 + 误差条）](../experiments/figures/fig2_accuracy_vs_params.png)

图 5-1 显示三模型收敛均稳定，无 loss 尖峰；图
5-2 直观呈现“参数量决定精度”的趋势，EfficientViM-M1
位于趋势线下方。

## **5.2 消融：HSM 在 64×64 下是负增益**

两组消融与主实验的唯一差异是
model.hsm_mode，其余字段逐项比对一致，单变量性质成立。α 变体直接不构建
HSM 混合器（即移除 3.2 节四条门控支路中的第二条，其余三条不变）；β 变体
把三个 stage 的 state 维度由 49/25/9 统一为 9/9/9。

表 5-2　HSM 消融结果

| **实验** | **与主实验的唯一差异** | **参数量 (M)** | **Top-1 逐种子 (%)** | **均值 ± 标准差 (%)** | **Δ (pp)** |
|----|----|----|----|----|----|
| 完整版 | — | 5.81 | 49.60 / 49.45 / 50.56 | 49.87 ± 0.60 | 参照 |
| α：去掉 HSM | hsm_mode: hsm → none | 4.79 | 53.04 / 53.32 / 53.16 | **53.17 ± 0.14** | **+3.30** |
| β：统一 state | hsm_mode: hsm → uniform_state | 5.76 | 50.33 / 50.49 / 49.82 | 50.21 ± 0.35 | +0.34 |

![图 5-3　HSM 消融：三组均值、误差条与逐种子散点](../experiments/figures/fig3_ablation.png)

回答 Q2：**在 64×64 下是负增益**。

- α 的配对差值为 +3.44 / +3.87 / +2.60
  pp，三个种子全为正，且两组分布完全不重叠（α 最低 53.04%
  高于完整版最高的 50.56%），可判定为稳健效应而非种子噪声。

- β 的平均差 +0.34 pp，但配对差值符号翻转（+0.73 / +1.04 /
  −0.74），落在种子波动范围内。因此 β 只能支持“层级 state
  设计不是瓶颈”这一弱结论，**不能**宣称统一 state 有正向作用。

- 代价核算：HSM 多 1.022 M 参数（+17.6%）、FLOPs 由 34.3 M 增至 68.5
  M（+100%），换来的却是 −3.30 pp。α
  变体因此在参数量、FLOPs、延迟三个维度同时优于完整版（4.79 M / 34.3 M /
  6.77 ms 对 5.81 M / 68.5 M / 10.57 ms），属被支配设计（dominance）。

- 机制解释（假设，非结论）：本文输入仅 64×64，经 Stem 16 倍降采样后三个
  stage 的空间 token 数仅 16/4/1，stage2/3 的序列混合几乎没有可混合的
  空间位置，退化为近似全局池化加线性变换；极端地，stage3 的 L=1 使
  式 3-1 中沿序列维的 softmax 退化为常数，衰减门失去选择性。同时
  stage1 的状态维 N=49 甚至大于 token 数 16，“整段序列压缩到 N 维状态”
  的前提不再成立，压缩变为过参数化的重排。因此 HSM
  在该分辨率下引入的更多是额外参数与优化难度，而非有效的归纳偏置。这与原论文在
  224×224 上的结论并不矛盾，而是分辨率条件改变后的边界失效（外推参考：
  224×224 输入下 stage1 的 token 数达 3136，序列压缩重新有意义，故本文
  负结果不能推广到原论文设定）。BN 层的 γ
  统计在完整版与 α 之间几乎相同（层均值均约 0.193，无 γ \> 10
  的层），故**不能用 BN 崩塌解释 α 的提升**，上述机制仍属待验证假设。

## **5.3 效率分析：四个口径排序不一致**

表 5-3　效率对比（同一输入尺寸 64×64；延迟/吞吐为 CPU 4 线程口径）

| **模型** | **参数量 (M)** | **FLOPs (M)** | **每 epoch (s)** | **单张延迟 (ms)** | **吞吐 bs=64 (img/s)** |
|----|----|----|----|----|----|
| ResNet-18 | 11.23 | 296.2 | 27.8 | 5.45 | 444 |
| EfficientViM-M1 | 5.81 | 68.5 | 32.1 | **10.57** | 1010 |
| MobileNetV3-Small | 1.62 | 11.2 | 19.7 | 4.39 | 3129 |

回答 Q3：**不一致，这正是本节的主要发现**。按 FLOPs 排序为 ResNet-18 ≫
EfficientViM-M1 \> MobileNetV3-Small；按单张延迟排序变为 MobileNetV3-Small
4.39 \< ResNet-18 5.45 \< α 6.77 \< β 10.10 \< EfficientViM-M1 10.57
ms——FLOPs 处于中间水平的 EfficientViM 延迟反而最高，是 ResNet-18 的 1.94
倍；按批量吞吐排序又变为 3129 \> 1896 \> 1231 \> 1010 \> 444 img/s
（MobileNetV3-Small \> α \> β \> EfficientViM-M1 \> ResNet-18），
ResNet-18 由延迟第二快掉到吞吐最慢，其批量扩展性仅 2.4 倍（183→444
img/s），而 MobileNetV3-Small 达 13.7 倍。**四个口径给出四种排序**，任何
单一指标都不能单独代表端侧效率。

同口径 MPS 复测支持上述判断：在“warmup 50 次、每次计时前执行
torch.mps.synchronize、计时 50 次取中位”的协议下，batch=1 单张延迟为
ResNet-18 2.43 ms \< MobileNetV3-Small 3.41 ms \< EfficientViM-M1 5.70
ms——**EfficientViM 延迟最高在 CPU 与 MPS 两种设备口径下均成立**。

其原因是算术强度差异：EfficientViM
的算力集中在深度卷积与逐点卷积，计算访存比低，在 CPU
上难以吃满流水线；同时 batch=1 时固定开销占比高，延迟被放大，而 batch=64
摊薄开销后吞吐回升。因此**不能用 FLOPs
单独论证端侧高效**，必须同时报告实测延迟——这也解释了为何本文把效率评测拆成四个口径。

同一结论在 α 变体上得到印证：去掉 HSM 后延迟由 10.57 ms 降至 6.77
ms、吞吐由 1010 升至 1896 img/s，与精度提升方向一致，进一步支持“HSM
在此分辨率下是纯负担”的判断。

四个口径的并排对比见图 5-4。

![图 5-4　效率对比：参数量、FLOPs、单张延迟与批量吞吐（统一 64×64；延迟/吞吐为 CPU 4 线程口径）](../experiments/figures/fig5_efficiency.png)

## **5.4 逐类准确率分析**

以 seed 42 为例，EfficientViM-M1 最难的 5 类为 seal 7%、otter 12%、shrew
13%、beaver 15%、girl 19%，集中在细粒度动物与人物；最容易的 5 类为
motorcycle 83%、wardrobe 84%、plain 86%、road 86%、orange
88%，多为大目标或纹理显著的类别。图 5-5 给出 100
类按完整版准确率升序排列的曲线与三模型对比。

![图 5-5　逐类准确率（按完整版升序）与最差 15 类三模型对比](../experiments/figures/fig4_per_class.png)

两个观察值得注意：其一，α
消融的最差类别集合与完整版高度重合，说明完整版的失败模式不是 HSM
引入的特定类偏置，而是整体判别能力不足；其二，EfficientViM 与 ResNet-18
的差距分散在多数类别上，表现为小幅普遍落后，而非少数类别归零——这与 Top-1
相差 4.60 pp
的量级一致。由此推论，提升路径应放在整体容量与正则上，而非针对个别类别做补救。

为区分“整体判别能力不足”与“特定类系统性混淆”两个假设，我们进一步用
CIFAR-100 官方 20 超类聚合混淆矩阵做结构分析（图
5-6，完整版与 α 变体对照，seed 42）。结果表明两个因素同时存在：错误率
50.4% 中有 24.8%（1 251 / 5 040 张）发生在同一超类内部，约为随机水平（按
20 超类应为 5%）的 5 倍，说明错误高度结构化——Top-12 类级混淆对中 9
对为同超类细粒度混淆，最高者为 girl→woman（23
张），其后依次为 maple_tree→oak_tree（19）、bowl→plate（18）、tulip→rose（17）等；同时超类对角线差异极大（trees
87%、flowers 78% 最强，small mammals 35%、aquatic mammals 40%、reptiles
42% 最弱），说明整体判别力同样不足。此外，完整版与 α
变体的超类混淆矩阵逐格平均差仅 0.98 pp（最大 12.6
pp），即两者失败模式几乎同源——α 的 +3.30 pp 是全面的一致性提升，而非 HSM
引入特定类混淆后又被修复。

![图 5-6　混淆结构分析：20 超类聚合混淆矩阵（完整版 vs α，seed 42，行归一化 %，对角线为超类内正确率）与 Top-12 类级混淆对（绿 = 同超类内，红 = 跨超类）](../experiments/figures/fig7_confusion_analysis.png)

## **5.5 过拟合诊断**

表 5-4　训练动态与过拟合程度

| **模型** | **best epoch / 预算** | **最佳 val loss → 末轮 val loss** | **final train Top-1** | **train − test 差距** |
|----|----|----|----|----|
| ResNet-18 | 14 / 150 | 1.785 → 2.429 | 99.96% | 45.5 pp |
| EfficientViM-M1 | 21 / 100 | 1.961 → 3.125 | 99.93% | 50.1 pp |
| MobileNetV3-Small | 23 / 150 | 2.101 → 3.710 | 99.72% | 53.2 pp |

注：final train Top-1 与最佳/末轮 val loss 取 seed 42；差距 = final train Top-1 − 测试 Top-1（三种子均值）。

三个模型都在前 1/6 预算内达到最佳泛化，此后训练准确率逼近 100%、验证
loss 持续上升，是典型的重度过拟合（图
5-7）。直接原因是增强配方只保留几何变换：45 000
张训练图在 100～150 epoch 内被反复记忆。这一现象对结论的影响在第 6
章作为共同局限讨论——**表 5-1 的数字是“弱增强 +
早停选模”条件下的结果，不能外推为架构上限**。

![图 5-7　过拟合诊断：final train Top-1 与 test Top-1 对比](../experiments/figures/fig6_overfitting.png)

## **5.6 讨论**

综合来看，在课程级的小分辨率、小预算设置下，EfficientViM
的结构优势没有转化为精度优势，其宣称的效率优势也只在参数与 FLOPs
口径上成立，在 CPU 与 MPS 实测延迟上反而落后。HSM
的负增益指向一个更具体的判断：这类面向长序列的混合设计依赖足够大的空间分辨率，当特征图退化到
2×2
时，其收益被额外参数与优化难度抵消。这既解释了本文的结果，也给出了后续验证的方向（见
6.2）。

# **第 6 章 局限性与未来工作**

## **6.1 局限性**

1.  **增强过弱导致过拟合**。仅使用随机裁剪与水平翻转，未加 Mixup /
    CutMix / label smoothing，三个模型训练 Top-1 均达 99.7%
    以上。因此本文比较的是“弱正则条件下的相对表现”，绝对精度被系统性压低；若补上强增强，模型间差距可能缩小甚至改变排序，这属于尚未验证的部分。

2.  **分辨率受算力约束**。64×64 是为在课程时间内完成 15
    组实验的折中（96×96 需 8.3 h）。其副作用是 EfficientViM
    的层级设计失去发挥空间（stage2/3 仅 2×2 / 1×1），因此 5.2
    节的负结果**只在 64×64 条件下成立**，不能据此否定 HSM 在 224×224
    上的有效性。这是本文最重要的边界条件。

3.  **训练预算不等**。EfficientViM 100 epoch、基线 150 epoch。虽然 α
    在同等预算下反超说明消融结论稳健，但主表的 4.60 pp
    差距中仍可能含少量预算因素。

4.  **效率测量不完整**。延迟与吞吐主口径为 CPU 4 线程，属相对比较；MPS
    已按逐次同步协议复测单张延迟（5.3 节，两种设备口径下 EfficientViM
    均最慢），但显存峰值在 MPS 上无查询接口、一栏为空；未在手机或 NPU
    上验证。因此“EfficientViM 延迟更高”应限定为“CPU 4 线程 / MPS、64×64
    输入、batch=1”。

5.  **统计功效有限**。单数据集、3 个种子。α 的效应（+3.30
    pp）远大于种子波动，可信度高；但 β 的 +0.34 pp 与组内 1～3 pp
    的极差同量级，只能按“无显著差异”处理。

6.  **缺失的分析**。训练权重未入库（本地保存）。混淆矩阵与高置信错误
    样本数据已从本地权重重新推理落盘入库（每 run 的
    confusion_matrix.json / error_cases.json，见附录 A 问题 4），对应的
    超类混淆结构与 Top-12 混淆对分析见 5.4 节图 5-6；但测试集原图未随
    产物保存，逐图错误案例展示不可复现，属于仍未补齐的分析。

## **6.2 未来工作**

（1）补齐强增强配方（Mixup / CutMix / label
smoothing）后重跑主实验，检验精度排序是否稳定；（2）在 96×96 与 128×128
上重做 HSM 消融，确认“分辨率越低 HSM
越有害”这一边界是否成立；（3）在手机或 NPU
上测真实端到端延迟与内存占用，替换当前的 CPU
相对测量；（4）保存被误判样本的原图（当前产物仅含索引与置信度），以支持逐例错误分析；（5）若算力允许，在
ImageNet 子集上验证结论是否随数据规模变化。

## **6.3 伦理声明**

本文使用公开学术数据集 CIFAR-100[14]，不含个人敏感信息；训练在单张
消费级 GPU（Apple MPS）上完成，15 组实验合计约 5 小时，能耗与碳排放
适度；模型仅用于课程研究与教学评估，不存在部署误用场景。生成式 AI 的
使用范围与人工核验方式见附录 C，全组成员对报告内容负责。

# **第 7 章 结论**

本文在 CIFAR-100（64×64、统一划分与统一超参、3 个随机种子）上复现了
EfficientViM-M1，并与 ResNet-18、MobileNetV3-Small
做了受控对照，主要结论有三：

1.  在统一协议下，EfficientViM-M1（49.87 ± 0.60%）未超过同量级卷积基线
    ResNet-18（54.47 ± 0.68%），仅高于轻量基线 MobileNetV3-Small（46.49
    ± 1.56%）；其优势体现在成本侧——参数量为 ResNet-18 的 52%、FLOPs 为
    23%。

2.  HSM 混合器在 64×64 输入下为负增益：去掉后精度提升 3.30 pp（53.17 ±
    0.14%），且参数量、FLOPs 与延迟同时下降，属被支配设计；将三个 stage
    的 state 统一为 9/9/9 与完整版无显著差异，说明层级 state
    设计不是瓶颈。该结论受分辨率条件限制。

3.  “高效”依赖度量口径：参数量、FLOPs、单张延迟与批量吞吐给出四种不同排序，FLOPs
    不能单独作为端侧效率的证据，必须辅以实测延迟。

综上，EfficientViM
类结构在低分辨率小算力场景下的收益需要重新评估；本文给出的统一协议与多口径效率评测方法，可作为后续同类复现工作的比较基准。

# **参考文献**

\[1\] He K, Zhang X, Ren S, et al. Deep residual learning for image
recognition\[C\]//Proceedings of the IEEE Conference on Computer Vision
and Pattern Recognition (CVPR). 2016: 770-778.

\[2\] Howard A, Sandler M, Chu G, et al. Searching for
MobileNetV3\[C\]//Proceedings of the IEEE/CVF International Conference
on Computer Vision (ICCV). 2019: 1314-1324.

\[3\] Zhu L, Liao B, Zhang Q, et al. Vision Mamba: Efficient visual
representation learning with bidirectional state space
model\[C\]//International Conference on Machine Learning (ICML). 2024.

\[4\] Lee S, Choi J, Kim H J. EfficientViM: Efficient vision Mamba with
hidden state mixer-based state space duality\[C\]//Proceedings of the
IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).
2025.

\[5\] Sandler M, Howard A, Zhu M, et al. MobileNetV2: Inverted residuals
and linear bottlenecks\[C\]//Proceedings of the IEEE Conference on
Computer Vision and Pattern Recognition (CVPR). 2018: 4510-4520.

\[6\] Hu J, Shen L, Sun G. Squeeze-and-excitation networks\[C\]//Proceedings
of the IEEE Conference on Computer Vision and Pattern Recognition
(CVPR). 2018: 7132-7141.

\[7\] Vaswani A, Shazeer N, Parmar N, et al. Attention is all you
need\[C\]//Advances in Neural Information Processing Systems (NeurIPS).
2017: 5998-6008.

\[8\] Dosovitskiy A, Beyer L, Kolesnikov A, et al. An image is worth
16×16 words: Transformers for image recognition at scale\[C\]//International
Conference on Learning Representations (ICLR). 2021.

\[9\] Liu Z, Lin Y, Cao Y, et al. Swin Transformer: Hierarchical vision
transformer using shifted windows\[C\]//Proceedings of the IEEE/CVF
International Conference on Computer Vision (ICCV). 2021: 10012-10022.

\[10\] Gu A, Goel K, Ré C. Efficiently modeling long sequences with
structured state spaces\[C\]//International Conference on Learning
Representations (ICLR). 2022.

\[11\] Gu A, Dao T. Mamba: Linear-time sequence modeling with selective
state spaces\[C\]//Conference on Language Modeling (COLM). 2024.

\[12\] Touvron H, Cord M, Sablayrolles M, et al. Going deeper with image
transformers\[C\]//Proceedings of the IEEE/CVF International Conference
on Computer Vision (ICCV). 2021: 32-40.

\[13\] Loshchilov I, Hutter F. Decoupled weight decay
regularization\[C\]//International Conference on Learning
Representations (ICLR). 2019.

\[14\] Krizhevsky A. Learning multiple layers of features from tiny
images\[R\]. Toronto: University of Toronto, 2009.

\[15\] Paszke A, Gross S, Massa F, et al. PyTorch: An imperative style,
high-performance deep learning library\[C\]//Advances in Neural
Information Processing Systems (NeurIPS). 2019: 8026-8037.

# **附录 A　实验记录与问题清单**

表 A-1　15 组实验的逐种子 Top-1（%，测试集）

| **实验组** | **seed 42** | **seed 2024** | **seed 2025** | **均值 ± 标准差** |
|----|----|----|----|----|
| ResNet-18 | 54.57 | 55.09 | 53.75 | 54.47 ± 0.68 |
| EfficientViM-M1 | 49.60 | 49.45 | 50.56 | 49.87 ± 0.60 |
| MobileNetV3-Small | 45.45 | 48.28 | 45.73 | 46.49 ± 1.56 |
| EfficientViM-M1（α：无 HSM） | 53.04 | 53.32 | 53.16 | 53.17 ± 0.14 |
| EfficientViM-M1（β：统一 state） | 50.33 | 50.49 | 49.82 | 50.21 ± 0.35 |

问题清单：

1.  **MPS 计时不稳定**：早期用 MPS 测延迟，方差达
    ±30%，且无显存查询接口；后按“warmup 50 + 每次计时前
    torch.mps.synchronize + 计时 50 取中位”的协议复测，得到稳定的 MPS
    口径（5.3 节）。显存峰值仍无接口，结论仅作 CPU/MPS 相对比较。

2.  **训练轮数与官方不一致**：官方 300 epoch，本课程按比例裁到
    100，属预算约束下的主动裁剪，已在 4.3 说明。

3.  **重度过拟合**：首轮实验即出现 train 99.9% / test 50%
    的极端差距，排查确认为增强配方过弱（非代码错误），作为共同局限写入第
    6 章。

4.  **权重未入库**：best.pt 单组约 20 MB，15
    组超仓库容量限制，改为本地保存。混淆矩阵与高置信错误样本已由
    scripts/dump_eval_artifacts.py 从本地 best.pt 重新推理落盘：每 run
    的 confusion_matrix.json（计数 + 行归一化）与 error_cases.json（全量
    误分类按置信度排序）已入库，且逐 run 校验重评 top1 与
    metrics_test.json 逐位一致；可视化见 5.4 节图 5-6。

# **附录 B　复现说明**

## B.1 仓库结构

```
efficientViM-reproduction/
├── official/          # 官方代码原样副本（commit 304340c，未修改）
├── src/
│   ├── models/        # efficientvim.py（适配版）+ baselines.py + 工厂
│   ├── data/          # CIFAR100DataModule（seed=42 分层划分）
│   ├── engine/        # trainer.py（fit / checkpoint / CSV 日志）
│   └── evaluation/    # evaluate_model / 逐类 / 混淆 / 错误样本
├── configs/           # 5 份实验 yaml + 模板（见 B.2）
├── scripts/           # 训练、汇总、效率、复核、出图、评估产物脚本
├── experiments/
│   ├── runs/          # 15 组 run 产物（log.csv / record.yaml / ...）
│   ├── splits/        # 锁定的划分索引
│   ├── figures/       # 图 5-1～5-7 数据图
│   └── summary/       # 汇总 CSV / 复核结果 / 延迟表（CPU 与 MPS）
├── docs/              # 设计决议、环境记录、复核报告
└── tests/             # 单元/验收测试（含与官方模型逐位一致性）
```

## B.2 配置文件对照

表 B-1　配置文件对照（5 份实验配置 + 派生模板）

| 配置 | 用途 | 与主实验差异 |
|----|----|----|
| configs/efficientvim_m1.yaml | 主模型 EfficientViM-M1 | — |
| configs/baseline_resnet18.yaml | ResNet-18 基线 | model.name / lr / epochs |
| configs/baseline_mobilenetv3_small.yaml | MobileNetV3-Small 基线 | 同上 |
| configs/ablation_alpha_none.yaml | 消融 α | model.hsm_mode: none |
| configs/ablation_beta_uniform.yaml | 消融 β | model.hsm_mode: uniform_state |
| configs/experiment_template.yaml | 模板 | 仅作派生母本，不直接运行 |

## B.3 环境版本

表 B-2　训练机与复测机的环境版本

| 项 | 训练机（Mac，MPS） | 复测机（Windows，CPU） |
|----|----|----|
| Python | 3.11.18（uv 管理） | 3.10 |
| PyTorch / torchvision | 2.8.0 / 0.23.0 | 2.14.1 / — |
| timm | 0.5.4（官方 pin） | 0.5.4 |
| numpy | 1.25.0 | — |
| 精度 | fp32（AMP 关闭） | fp32 |

版本决策：torch 2.15 在 macOS 14.6 的 MPS 上对转置非连续 3D matmul
原生崩溃，降级 2.8.0；timm 保持官方 pin 0.5.4，适配副本改 2 行 import
路径（3.5 节）。完整清单见 requirements.txt 与 docs/environment.md。

## B.4 一键复现命令

环境：`pip install -r requirements.txt`。每条训练命令的 git commit、
完整命令与产物清单由 record.yaml 自动落盘。

```bash
# 0) 单元/验收测试（模型逐位一致性、消融开关、训练组件）
pytest tests/

# 1) 主实验 9 组（--seed 依次取 42/2024/2025）
python scripts/train_experiment.py configs/efficientvim_m1.yaml --seed 42
python scripts/train_experiment.py configs/baseline_resnet18.yaml --seed 42
python scripts/train_experiment.py configs/baseline_mobilenetv3_small.yaml --seed 42

# 2) HSM 消融 6 组（与主实验唯一差异 = model.hsm_mode）
python scripts/train_experiment.py configs/ablation_alpha_none.yaml --seed 42
python scripts/train_experiment.py configs/ablation_beta_uniform.yaml --seed 42

# 3) 评估产物（混淆矩阵/高置信错误样本；需本地 best.pt）
python scripts/dump_eval_artifacts.py

# 4) 复核、效率与汇总（汇总表全部现算，禁止手抄）
python scripts/review_runs.py
python scripts/check_efficiency.py
python scripts/check_efficiency.py --latency --batches 1 16 64 --warmup 20 --reps 50
python scripts/check_efficiency.py --latency --device mps --batches 1 16 64 --warmup 50 --reps 50
python scripts/summarize_results.py
python scripts/make_figures.py
```

单 run 产物：log.csv（逐 epoch）、best.pt（本地）、last.pt（断点续训
快照）、metrics_test.json、bn_gamma_stats.json、record.yaml。

常见问题：timm 报 `No module named timm.layers` → 用 0.5.4 时需适配版
import 路径（见 3.5）；MPS 崩溃 `arrayViewWithShape:strides:` → torch
版本与 macOS ABI 不匹配，降级 2.8.0；Windows 下 num_workers 建议保持 0
（多进程开销反噬小图训练）。

## B.5 训练稳定性监测

每个 run 落盘全部 38 个 BN 层 γ 的 mean/std/max/min 与全局最大值
（bn_gamma_stats.json）。EfficientViM-M1 三个种子的 gamma_max_overall 为
0.813/0.716/0.842，远离 0 与饱和区，未观察到 γ 塌缩或爆炸；15 组 run
全部按同一预算正常收敛，无 NaN/发散记录，best epoch 分布在 13–28。
自动复核（scripts/review_runs.py）共 293 项检查、0 FAIL。

# **附录 C　分工与 AI 使用声明**

**分工**（组内一致确认）：

| 成员 | 角色 | 主要贡献 |
|----|----|----|
| 蒋青妤（202425330212） | 模型实现与实验 | 官方代码适配与逐位一致性验收、消融开关设计与 α/β 消融执行、第 3 章（图 3-1/3-2）、5.2 消融机制讨论、6.3 伦理、附录 B；15 组 run 中的 6 组消融 |
| 刘钰希（202425330213） | 结果汇总与复核 | 数据划分模块、汇总/复核/可视化脚本、第 4 章与 5.1/5.3/5.4/5.5、表 4-1～5-4、图 5-1～5-7、附录 A；混淆矩阵与错误样本数据落盘 |

**AI 使用声明**（按课程指导书 §10.2）：本项目使用生成式 AI（Claude
Code）辅助完成代码脚手架与实验脚本编写、批量实验执行监控、报告初稿的
文字整理与图表工具链（PlantUML）搭建。人工核验方式：（1）报告中的全部
数字由 scripts/summarize_results.py 从 metrics_test.json 现算生成，
禁止手抄，AI 生成的文字仅在其与 CSV/record.yaml 一致时保留；（2）AI
辅助编写的代码经单元/验收测试（含与官方模型的逐位一致性校验 T7/T10）
与组员人工 review；（3）实验设计、假设定义与结论措辞由组员决定并核对
原始日志。全组成员对报告的全部内容负责。
