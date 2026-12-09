# EfficientViM 复现报告（工作稿）

> 工作文档：各章按 docs/report-plan.md 分工填充；数字一律以 experiments/summary/*.csv
> 与 record.yaml 为准。终稿转 Word/PDF（NeurIPS 风格），图放 paper/figures/。
> 措辞遵循指导书附录范例：结论不超出证据，区分观察与解释。
> 分工进度（2026-11-19）：A 侧全部完成（摘要/1/2/3/5.2/6-A 段/7/附录）；B 侧待填（4/5.1/5.3/5.4/6-B 段）。

**摘要**（A 执笔，~310 字）

在边缘设备上以低计算成本取得高精度是轻量级视觉模型的核心设计目标。本项目复现
CVPR 2025 提出的层级式视觉状态空间模型 EfficientViM，将其适配为从零训练版本，在
统一协议下与 ResNet-18、MobileNetV3-Small 两个卷积基线比较，并对核心组件 HSM
状态空间混合器进行消融。实验在 CIFAR-100（64×64 输入，45000/5000/10000 划分）上
进行，三模型各训练 3 个种子；EfficientViM-M1 含 5.81M 参数、68.5 MFLOPs。最重要
的结果有二：其一，EfficientViM-M1 取得 49.87%±0.60% 的 test top-1，未超过参数量
更大的 ResNet-18（54.47%±0.68%），成本-精度折中假设不支持；其二，移除 HSM 混合器
反而使精度上升 3.30 个百分点（三个种子方向一致），HSM 有效性假设不支持。效率统计
显示 FLOPs 排序与 CPU/MPS 实测延迟排序均不一致，效率排序假设成立。上述结果表明在
本课程设置下 HSM 序列混合是负收益组件、层级状态设计的贡献有限；其机制解释与外推
限制在正文中讨论。

**关键词**：视觉状态空间模型；EfficientViM；CIFAR-100；消融实验；复现研究

---

## 1 引言（A 执笔，~800 字）

卷积神经网络与视觉 Transformer 的持续演进使图像分类精度大幅提升，但边缘与端侧
部署场景对参数量、计算量和推理延迟有严格约束，高效率视觉骨干因此成为活跃的研究
方向。注意力机制的计算量随 token 数二次增长，难以直接用于高分辨率输入；状态空间
模型（SSM）以固定大小的隐状态压缩历史信息，将序列建模的复杂度降为线性，被视为
高效率视觉识别的一条可行路线。EfficientViM（CVPR 2025）是该路线的近期代表：它以
隐状态长度受限的 HSM-SSD 混合器替代注意力，配合层级式 stage 设计与多尺度隐状态
融合头，在 ImageNet 系列基准上给出了有竞争力的精度-效率折中。

然而，原论文未报告小分辨率、从零训练、有限训练预算等资源受限条件下的行为，其
核心组件 HSM 在空间 token 数极少时的有效性缺乏独立检验；也缺少与同量级卷积网络
在完全统一协议下的对照实验。由此，值得研究的问题是：**EfficientViM 的结构优势在
低算力的课程复现设置下是否仍然成立？** 为回答该问题，本项目在 CIFAR-100（64×64
输入）上从零复现 EfficientViM-M1，以 ResNet-18 与 MobileNetV3-Small 为基线，统一
数据划分、增强、优化器与训练预算，每条件训练 3 个种子；在此基础上对 HSM 混合器
进行两组单变量消融（整体移除、去层级化），并进行参数量/FLOPs/延迟/吞吐的效率统计
与逐类误差分析。本项目全部数字可追溯到 `record.yaml`、`log.csv` 与自动生成的汇总
表，共 15 组 run。

本项目检验三个假设（在 §5/§7 逐条裁定）：

- **H1（成本-精度折中）**：相近参数量级下，EfficientViM 能取得优于轻量 CNN 的
  精度折中；
- **H2（HSM 有效性）**：HSM 层级状态混合是精度贡献组件，移除后精度下降；
- **H3（效率排序）**：FLOPs 排序与实测延迟排序不一致（状态空间模块单图摊销问题）。

实验结果对 H1、H2 均不支持、对 H3 支持。与"复现出正向优势"相比，本报告的结论以
负结果为主；我们认为在课程预算内得到可追溯、方向一致的负结果，同样构成对原论文
适用边界的有效检验，其机制解释与外推范围在 §5.2 与 §6 中讨论。后文安排：§2 相关
工作，§3 方法，§4 实验设置，§5 结果与分析，§6 局限与伦理，§7 结论。

## 2 相关工作（A 执笔，~620 字）

**卷积轻量骨干。** ResNet 以残差连接确立了深层 CNN 的稳定训练范式，至今仍是分类
任务的常用对照；MobileNet 系列以深度可分离卷积大幅压缩计算量，MobileNetV3 进一步
结合神经结构搜索与 SE 注意力、h-swish 激活改进精度-效率折中。二者均以局部卷积
堆叠建模，感受野的增长依赖深度堆叠，无显式的全局序列混合器。

**视觉 Transformer 与层级设计。** ViT 将图像切分为 patch 序列后用全局自注意力
建模，在大规模预训练下性能突出，但注意力对 token 数的二次开销限制了其在小数据、
低分辨率场景的可用性；Swin 等层级式变体以窗口注意力降低复杂度，并确立了
PatchMerging 式逐级下采样的层级范式。EfficientViM 的三 stage 层级结构与
PatchMerging 模块沿用了该设计思想，区别在于序列混合器由注意力替换为状态空间
混合器。

**状态空间序列模型。** S4 将连续状态空间方程离散化，以固定隐状态实现线性复杂度
的长序列建模；Mamba 引入输入相关的选择机制与硬件感知扫描，成为序列任务的强基线；
Vim/Mamba-Vision 将其迁移至图像，把 patch 序列交由双向 SSM 建模。EfficientViM 与
之同源，但以"每 stage 固定 N 维隐状态"的受限设计替代逐 token 的状态传递，将序列
混合压缩为单次矩阵乘与回投影，并以多尺度隐状态融合头替代末端池化分类。本项目的
复现对象即这一设计，其中层级状态维（N=49/25/9）是其与既有线性注意力/ViM 模型的
主要结构差异。

**门控与残差缩放。** LayerScale 在残差支路上乘以逐通道可学小系数以稳定深网络
训练；EfficientViM Block 将其推广为 sigmoid 门控形式，四条支路（两组深度卷积、
序列混合器、FFN）各自在"恒等"与"变换"之间可学插值。本项目保留该机制，并利用其
支路结构实现 HSM 消融开关（§3.2/§5.2）。

与主论文的关系：本项目不改动模型前向数学，仅做运行环境适配（§3.4）；与基线的
关系：三个模型共享数据划分、增强、记录与复核协议，差异仅在骨干结构与参数规模
（§4）。

## 3 方法（A 执笔，~1450 字）

### 3.1 整体结构

EfficientViM 是面向高效率视觉识别的层级式视觉状态空间模型，其核心思想是把每个
stage 的空间特征展平为 token 序列，用隐状态长度受限的状态空间混合器（HSM-SSD）建模
全局依赖，并将各 stage 的隐状态汇聚到分类头。图 1 给出本项目的整体结构。

![图 1  EfficientViM 整体结构（自绘）](figures/fig1_overview.png)

模型入口为 Stem：四个 3×3 卷积（步长 2，BN+SiLU，末层无激活）将输入
3×64×64 逐级下采样至 128×4×4，共 16 倍降采样。随后接三个 stage，每个 stage 含
2 个 EfficientViM Block，通道宽分别为 128/256/512；相邻 stage 之间由 PatchMerging
完成空间减半与升维（1×1 卷积升维 → 3×3 深度卷积步长 2 → squeeze-and-excite →
1×1 卷积降维，附两条残差深度支路），特征图空间尺寸依次为 4×4 → 2×2 → 1×1。

与多数 Vision Transformer 逐层输出单路特征不同，EfficientViM 的每个 Block 在做
序列混合的同时输出一个 N 维隐状态 h；分类头采用**多尺度隐状态融合**：三个 stage 的
隐状态与末层输出各经层归一化与全局平均池化，映射为 100 类 logits，以可学习的
softmax 权重 w₁…w₄ 加权求和得到最终输出。本项目复现的 M1 变体含 5.81M 参数，
64×64 输入下计算量 68.5 MFLOPs（2×MAC 口径）。

### 3.2 EfficientViM Block 与 HSM-SSD

每个 Block 含四条门控支路。记可学门参数 αᵢ∈R^d（初始化 1e-4），前向计算为：

- x ← (1−α₀)⊙x + α₀⊙DWConv₁(x)　（3×3 深度卷积，BN）
- x ← (1−α₁)⊙x + α₁⊙HSMSSD(LN(x))　（序列混合，同时输出隐状态 h）
- x ← (1−α₂)⊙x + α₂⊙DWConv₂(x)
- x ← (1−α₃)⊙x + α₃⊙FFN(x)　（1×1 卷积升维 4 倍再降回，BN）

其中 αᵢ = σ(αᵢ^param)（sigmoid 门控 LayerScale），FFN 内部为 Conv1×1–BN–SiLU–Conv1×1。
该设计使每条支路均可学地在"恒等"与"变换"之间插值；消融 α（§5.2）即移除第二条支路的
HSMSSD，其余三条支路保持不变。

HSM-SSD 的计算流程见图 2。记某 stage 经层归一化后的 token 序列为
X∈R^{d×L}，L=H×H 为空间 token 数，N 为隐状态维。首先由 1×1 卷积投影出
B, C, Δ∈R^{N×L} 三组序列（经 3×3 深度卷积做局部平滑后按通道切分）；
可学衰减参数 A_p∈R^N 与 Δ 相加后沿序列维 softmax 得到逐位置的衰减门

  Â = softmax_L(Δ + A_p)，　Â∈R^{N×L}

随后将输入压缩为 N 维隐状态并回投影：

  h = X·(Â⊙B)ᵀ ∈ R^{d×N}　（状态压缩）
  g = h⊙SiLU(W_z h) + h⊙D　（门控，W_z 投影至 d 维，D 为可学标量）
  y = W_out(g)·C ∈ R^{d×L}　（回投影到 token 序列）

![图 2  HSM-SSD 模块计算流程（自绘）](figures/fig2_hsmssd.png)

层级状态设计是该模型与既有线性注意力/ViM 模型的主要结构差异：三个 stage 的状态维
N 取 49/25/9（即 7²/5²/3²），随空间分辨率下降而收窄；stage1 空间 token 数最多
（16 个），以最大状态保留空间细节，深层语义聚合后以最小状态换效率。该设计的实际
贡献由本项目的消融实验裁定（§5.2）：去除层级化（三 stage 统一 N=9）对精度影响
有限，而整个移除 HSMSSD 反而提升精度，故层级状态设计并非本项目设定下的精度瓶颈。

### 3.3 损失与训练目标

训练采用交叉熵损失（无标签平滑）：L = −(1/B)Σᵢ log p_{yᵢ}(xᵢ)，其中 p 为模型经
softmax 融合头的类别后验，yᵢ 为 CIFAR-100 类别标签。优化器为 AdamW（学习率 2e-3，
权重衰减 0.05，β=(0.9,0.999)，ε=1e-8），学习率调度为带预热的余弦退火：前 5 个
epoch 由 2e-6 线性升至 2e-3，其后按余弦退火降至 2e-5。完整实验设置（数据划分、
增强、批量、硬件）见 §4；上述超参沿用官方 ImageNet 配方并按课程预算裁剪（§4 表 3）。

### 3.4 实现适配与基线差异

本项目基于官方代码（MIT License，commit 304340c）构建适配版 `src/models/efficientvim.py`，
与官方的差异共 4 处，均不影响前向数学：（1-2）`trunc_normal_` 与 `SqueezeExcite` 的
import 路径由 `timm.layers` 改为 `timm.models.layers`，以兼容锁定的 timm 0.5.4；
（3）剥离顶层 fvcore 依赖与 `flops()` 方法（其内部硬编码 CUDA 调用），FLOPs 统计改由
外部脚本以 torch 原生计数器完成；（4）新增消融开关参数 `hsm_mode`（"hsm"/"none"/
"uniform_state"），默认值下与官方模型逐位一致（同种子输出 allclose atol=1e-6，
官方 state_dict 可 strict 载入，验收测试 T7/T10）。

与两个卷积基线的结构差异：ResNet-18 与 MobileNetV3-Small 均以局部卷积堆叠建模，
无序列混合器与隐状态融合头；EfficientViM 则以 HSM-SSD 做全局序列混合、以多尺度
隐状态融合做分类。三者的参数量（11.23M/1.62M/5.81M）与计算量（296.2/11.2/68.5
MFLOPs）差异使"成本-精度折中"（H1）与"效率排序"（H3）两组假设可被检验。

## 4 实验设置（B 执笔，约 1100 字）

（待撰写：数据与划分/预处理增强/表3 论文原设置vs课程设置/硬件/种子与选模协议/效率统计口径；
素材见 docs/report-plan.md §六）

<!-- B 填：表1 复现环境 / 表2 数据集与划分 / 表3 论文原设置vs课程设置对照 -->

## 5 结果与分析（B 执笔，约 2200 字）

### 5.1 主结果（B，约 600 字）

（待撰写：表4 主结果 mean±std + 图3 训练曲线 + 图4 准确率-参数量散点 → H1 裁定。
注意 α 的 std 用 0.14。素材：summary/main_results.csv、docs/experiment-review.md）

### 5.2 HSM 消融（A 执笔讨论，约 700 字）

表 5 与图 5 给出 HSM 消融结果。**观察**如下：在 3 个种子和本课程设置下，完整模型
test top-1 为 49.87%±0.60%；消融 α（移除 HSMSSD，其余三条门控支路不变）为
53.17%±0.14%，比主实验高 3.30 个百分点；消融 β（三个 stage 状态维统一为 9，
去层级化）为 50.21%±0.35%，比主实验高 0.34 个百分点。

![图 5  HSM 消融：逐种子散点与 Δ 标注](../experiments/figures/fig3_ablation.png)

<!-- 表5（B 已备数据）：完整 49.87±0.60 / α 53.17±0.14 (+3.30) / β 50.21±0.35 (+0.34)，
     含参数量列 5.81/4.79/5.76 M，数据源 summary/ablation_results.csv -->

逐种子配对来看，α 相对完整模型的提升在三个种子上一致（+3.44/+3.87/+2.60 pp，
对应种子 42/2024/2025），方向全部为正且幅度远大于两组各自的标准差（0.60/0.14），
可认为并非种子噪声所致；β 的提升（+0.34 pp）与种子间波动同量级（其标准差 0.35
与完整模型的 0.60 相当），属弱证据。同时，α 变体的参数量由 5.81M 降至 4.79M、
FLOPs 由 68.5 降至 34.3 MFLOPs，即移除 HSMSSD 在精度与效率两个维度上同时改善。

据此裁定 **H2 不支持**：在课程设置下，HSM 层级状态混合不是精度贡献组件；去除
层级化（β）对精度影响有限，说明层级状态设计本身并非精度瓶颈。

对负结果的机制，我们提出两点**解释**（属假设，待更高分辨率实验检验）。其一，
序列过短导致混合器退化：64×64 输入经 Stem 16 倍降采样后，三个 stage 的空间 token
数仅 16/4/1，HSM-SSD 中沿序列维 softmax 的衰减门在 L=4、L=1 时几乎失去选择性
（L=1 时退化为常数），"整段序列压缩到 N 维状态"的前提在深层不再成立；stage1 的
状态维 N=49 甚至大于 token 数 16，压缩变为过参数化的重排。其二，优化负担：HSMSSD
引入约 1M 参数与近半数计算量（68.5→34.3 MFLOPs），在 100 epoch、无强增强的小数据
设定下，该支路更可能贡献过拟合而非有效归纳偏置。上述机制若成立，可外推预期：在
224×224 输入下 stage1 的 token 数达 3136，HSM 的序列压缩重新有意义，本节负结果
未必能推广到原论文设定（§6）。

### 5.3 效率统计（B，约 400 字）

（待撰写：表6 + 图6 → H3 裁定；CPU 与 MPS 双口径。素材：efficiency_latency.csv、
efficiency_latency_mps.csv；batch-1 延迟 CPU 与 MPS 均为 ResNet 2.43ms < MobileNet 3.41ms
< EffViM 5.70ms，FLOPs 排序 MobileNet 11.2 < EffViM 68.5 < ResNet 296.2 MFLOPs）

### 5.4 误差分析（B，约 500 字）

（待撰写：图7 逐类 + 图8 混淆热图 + 高置信错误样本案例。素材：experiments/runs/*/
confusion_matrix.json、error_cases.json、fig4_per_class.png）

## 6 局限与伦理（A+B，约 600 字）

### 6.1 局限（A 段：设置与外推）

本报告全部结论受限于课程缩减设置，外推需谨慎。**算力缩减**：训练轮数为 100
（EfficientViM 及其消融）/150（CNN 基线），远少于官方 300 epoch；输入 64×64 低于
官方 224×224；从零训练且未使用 Mixup/CutMix、EMA、标签平滑与 ImageNet 预训练，
与原论文的训练配方差距较大。**单数据集**：仅在 CIFAR-100 上验证，未覆盖
ImageNet 及其他域，对更大数据规模的适用性未知。**外推限制**：§5.2 的负结果建立
在"空间 token 数仅 16/4/1"的短序列条件上，其机制解释（§5.2）指向分辨率与序列
长度的适用边界；在高分辨率设定下结论可能反转，本文不做断言。**测量口径**：延迟
统计限于本机 CPU 与 Apple MPS 两种口径（附录 A），未覆盖 NVIDIA GPU 与批量部署
场景，H3 的结论仅在所测设备上成立。

### 6.2 局限（B 段：数据与过拟合）

（待撰写：增强偏轻→后半程过拟合（图9 final train vs test）、验证集选模与 test
单次评估的说明、CIFAR-100 类间相似性带来的数据偏差。素材：fig6_overfitting.png、
record.yaml final_train_top1）

### 6.3 伦理

本项目使用公开学术数据集 CIFAR-100，不含个人敏感信息；训练在单张消费级 GPU
（Apple MPS）上完成，单组 run 约 0.5–1.2 小时，能耗与碳排放适度；模型仅用于课程
研究与教学评估，不存在部署误用场景。生成式 AI 的使用范围与人工核验方式见附录 D，
全组成员对报告内容负责。

## 7 结论（A 执笔，~430 字）

本项目在 CIFAR-100（64×64）、三种子、统一协议下从零复现 EfficientViM-M1，并与
ResNet-18、MobileNetV3-Small 基线比较，逐条裁定引言提出的三个假设。

**H1（成本-精度折中）不支持。** EfficientViM-M1（5.81M 参数）test top-1 为
49.87%±0.60%，低于参数量近两倍的 ResNet-18（11.23M，54.47%±0.68%）4.60 个百分点，
仅高于更轻量的 MobileNetV3-Small（1.62M，46.49%±1.56%）3.38 个百分点；在相近
参数量级内未观察到优于轻量 CNN 的精度折中。

**H2（HSM 有效性）不支持。** 移除 HSMSSD（消融 α）后精度上升 3.30 个百分点，
且三个种子方向一致（+3.44/+3.87/+2.60 pp）；仅统一状态维（消融 β）时变化 0.34
个百分点，与种子间波动同量级。层级状态设计在本设置下既非精度瓶颈，其序列混合在
短序列上表现为负收益组件。

**H3（效率排序）支持。** FLOPs 排序为 MobileNetV3（11.2）< EfficientViM-M1
（68.5）< ResNet-18（296.2）MFLOPs，而 batch-1 延迟排序在 CPU 与 MPS 两种口径下
均为 ResNet-18（2.43 ms）< MobileNetV3（3.41 ms）< EfficientViM-M1（5.70 ms），
两排序不一致；状态空间模块的单图摊销劣势在所测两种设备上均出现。

综上，在本课程设置下 EfficientViM 的结构创新未转化为精度优势，但复现过程与两组
负结果为"线性状态空间混合器在小分辨率、短序列、有限预算条件下的适用边界"提供了
可追溯的证据；对更高分辨率设定下结论是否反转，本文不做断言（§6）。

## 参考文献（A 整理）

> 注：[1] 的作者名单需从 official/README 或论文 PDF 核补后填入。

1. EfficientViM: VIM with Speed in the Presence of Low Computational Overhead.
   CVPR 2025.
2. He K, Zhang X, Ren S, Sun J. Deep Residual Learning for Image Recognition.
   CVPR 2016.
3. Howard A, Sandler M, Chu G, et al. Searching for MobileNetV3. ICCV 2019.
4. Dosovitskiy A, Beyer L, Kolesnikov A, et al. An Image is Worth 16×16 Words:
   Transformers for Image Recognition at Scale. ICLR 2021.
5. Liu Z, Lin Y, Cao Y, et al. Swin Transformer: Hierarchical Vision Transformer
   using Shifted Windows. ICCV 2021.
6. Gu A, Goel K, Ré C. Efficiently Modeling Long Sequences with Structured State
   Spaces. ICLR 2022.
7. Gu A, Dao T. Mamba: Linear-Time Sequence Modeling with Selective State Spaces.
   COLM 2024.
8. Zhu L, Liao B, Zhang Q, et al. Vision Mamba: Efficient Visual Representation
   Learning with Bidirectional State Space Model. ICML 2024.
9. Touvron H, Cord M, Sablayrolles M, et al. Going Deeper with Image Transformers
   （LayerScale，CaiT）. ICCV 2021.
10. Hu J, Shen L, Sun G. Squeeze-and-Excitation Networks. CVPR 2018.

## 附录（A 整理）

### 附录 A  完整超参表

| 项 | EfficientViM-M1 及消融 | ResNet-18 / MobileNetV3-Small |
|---|---|---|
| 输入分辨率 | 64×64 | 64×64 |
| 数据集/划分 | CIFAR-100，45000/5000/10000（索引锁定 split_seed=42） | 同左 |
| 训练增强 | RandomCrop(64, pad=4) + HorizontalFlip（无 Mixup/CutMix） | 同左 |
| 归一化 | mean=(0.5071,0.4867,0.4408)，std=(0.2675,0.2565,0.2761) | 同左 |
| 批量 | 128 | 128 |
| 优化器 | AdamW（β=0.9/0.999，ε=1e-8） | 同左 |
| 学习率 | 2e-3 | 1e-3 |
| 权重衰减 | 0.05 | 0.05 |
| 调度 | cosine，warmup 5 epoch（2e-6→2e-3→2e-5） | cosine，warmup 5 epoch（1e-6→1e-3→5e-5） |
| epoch 数 | 100 | 150 |
| 标签平滑 | 0.0 | 0.0 |
| 精度 | fp32（AMP 关闭） | fp32 |
| 种子 | 42 / 2024 / 2025 | 同左 |
| 硬件 | MacBook（Apple Silicon，torch 2.8.0 MPS，fp32） | 同左 |
| 选模协议 | 按验证集 top-1 选 best epoch（13–28），test 仅最终评估一次 | 同左 |

注：EfficientViM 侧超参沿用官方 ImageNet 配方骨架并按课程预算裁剪（100/300 epoch、
warmup 20→5），基线侧 lr/epoch 为课程预算内的既有决议；取值依据与差异说明见
configs/*.yaml 注释、docs/model-design.md §2.1 与 B 执笔的表 3。

### 附录 B  一键复现命令

环境：Python 3.11.18 + `pip install -r requirements.txt`（torch 2.8.0/timm 0.5.4 等，
版本锁定依据见 docs/environment.md）。每条训练命令的 git commit、完整命令、产物
清单由 `record.yaml` 自动落盘。

```bash
# 0) 单元/验收测试（模型逐位一致性、消融开关、训练组件）
pytest tests/

# 1) 主实验 9 组（3 模型 × 3 种子；--seed 依次取 42/2024/2025）
python scripts/train_experiment.py configs/efficientvim_m1.yaml --seed 42
python scripts/train_experiment.py configs/baseline_resnet18.yaml --seed 42
python scripts/train_experiment.py configs/baseline_mobilenetv3_small.yaml --seed 42

# 2) HSM 消融 6 组（hsm_mode: none / uniform_state，其余与主实验单变量一致）
python scripts/train_experiment.py configs/ablation_alpha_none.yaml --seed 42
python scripts/train_experiment.py configs/ablation_beta_uniform.yaml --seed 42

# 3) 评估产物（混淆矩阵/高置信错误样本；逐 run 校验 top1 与 metrics_test.json 一致）
python scripts/dump_eval_artifacts.py

# 4) 复核与汇总（293 项自动检查；汇总表全部现算、禁止手抄）
python scripts/review_runs.py
python scripts/check_efficiency.py                        # 参数量 + FLOPs（64×64，2×MAC）
python scripts/check_efficiency.py --latency --batches 1 16 64 --warmup 20 --reps 50
python scripts/check_efficiency.py --latency --device mps --batches 1 16 64 --warmup 50 --reps 50
python scripts/summarize_results.py                       # main/ablation_results.csv、summary_tables.md
python scripts/make_figures.py                            # 图3–图9 数据图
```

单 run 产物：`log.csv`（逐 epoch）、`best.pt`、`metrics_test.json`、
`bn_gamma_stats.json`、`record.yaml`。

### 附录 C  BN γ 监测与训练稳定性

每个 run 在训练结束时记录全部 38 个 BN 层 γ 的 mean/std/max/min 与全局最大值
（`bn_gamma_stats.json`）。EfficientViM-M1 三个种子的 gamma_max_overall 分别为
0.813/0.716/0.842，均远离 0 与饱和区，未观察到 γ 塌缩或爆炸；15 组 run 全部按同一
预算正常收敛，无 NaN/发散记录，best epoch 分布在 13–28（验证集口径）。自动复核
（`scripts/review_runs.py`）共 293 项检查、0 FAIL。训练后期 train top-1 接近
99.9% 而 test top-1 约 49.9%，后半程过拟合的量化诊断由 B 在图 9 给出（§6.2）。

### 附录 D  分工与 AI 使用声明

**分工**（组内一致确认）：

| 成员 | 角色 | 主要贡献 |
|---|---|---|
| 蒋青妤（A） | 模型实现与实验 | 官方代码适配与逐位一致性验收、消融开关设计与 α/β 消融、方法章（图1/2）、消融讨论（5.2）、局限 A 段、结论、附录；训练 15 组 run 中的 6 组消融 |
| 队友（B） | 结果汇总与复核 | 数据划分模块、结果汇总/复核/可视化脚本、实验设置章（表1–3）、主结果/效率/误差分析章（表4–6、图3–9）、混淆矩阵与错误样本产物、局限 B 段 |

**AI 使用声明**（按指导书 §10.2）：本项目使用生成式 AI（Claude Code）辅助完成
代码脚手架与实验脚本编写、批量实验执行监控、报告初稿的文字整理与图表工具链
（PlantUML）搭建。人工核验方式：（1）报告中的全部数字由 `summarize_results.py`
从 `metrics_test.json` 现算生成，禁止手抄，AI 生成的文字仅在其与 CSV/record.yaml
一致时保留；（2）AI 辅助编写的代码经单元/验收测试（含与官方模型的逐位一致性
校验 T7/T10）与组员人工 review；（3）实验设计、假设定义与结论措辞由组员决定并
核对原始日志。全组成员对报告的全部内容负责。
