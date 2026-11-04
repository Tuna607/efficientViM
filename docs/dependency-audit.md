# EfficientViM 官方代码依赖审计报告

> 审计范围：`official/classification/`（commit `304340c`，2025-04-22）
> 审计日期：2026-11-04 ｜ 环境：macOS 14.6.1 / arm64（Apple Silicon，无 CUDA）/ Python 3.11.18 / uv 0.13.6 / 目标设备 PyTorch MPS
> 性质：只读分析，未安装任何包、未修改任何代码

---

## 1. 官方依赖清单分析

官方 `requirements.txt` 共 15 项（几乎全部不固定版本）：

| 包名 | 官方版本要求 | classification 是否使用 | 备注 |
|---|---|---|---|
| torch / torchvision | **未列出**（官方默认预装） | 是（核心） | 官方清单遗漏，按需自选版本 |
| timm | ==0.5.4 | 是（核心） | 唯一严格 pin 的包 |
| numpy | ==1.25.0 | 是 | 支持 Python 3.9–3.11 |
| fvcore | 未固定 | 是 | FLOPs 统计 |
| yacs | 未固定 | 是 | 配置系统 |
| termcolor | 未固定 | 是 | 日志着色 |
| tensorboard | 未固定 | 是（经 `torch.utils.tensorboard`） | 训练曲线记录 |
| Pillow | 未列出 | 仅 zip 数据路径 | torchvis ion 会自动带入 |
| PyYAML | **未列出** | 是（`utils/config.py` 顶层 `import yaml`） | **官方清单遗漏**，不装则 import 直接失败 |
| packaging | 未固定 | 否（timm 的传递依赖，自动安装） | 无需显式声明 |
| pytest | 未固定 | 否（开发辅助） | 本项目 tests/ 需要 |
| triton | 未固定 | 否 | CUDA/Linux 专用，macOS 无此包 |
| opencv-python | 未固定 | 否（classification 无任何 cv2 import） | detection/segmentation 才可能用 |
| submitit | 未固定 | 否 | 集群作业提交，本地不需要 |
| tensorboardX | 未固定 | 否 | 代码只用了 `torch.utils.tensorboard`，未 import tensorboardX |
| chardet | 未固定 | 否 | classification 无 import |
| yapf | ==0.40.1 | 否 | 代码格式化工具 |
| accimage | 未列出 | 否（try-import 可选加速后端） | 不装则自动回退 Pillow |

**两个关键发现**：
1. 官方 requirements 漏掉了自己代码实际需要的 **PyYAML**（`utils/config.py:12` 顶层 `import yaml`，虽然对应函数已被注释，但 import 不可省）。
2. **fvcore 是模型文件的顶层依赖**（`models/EfficientViM.py:9` `from fvcore.nn import flop_count`），只要 import 模型就必须安装——即使不做 FLOPs 统计。

## 2. 实际代码 import 与调用关系

### 2.1 模型定义与注册（models/）

- `models/EfficientViM.py`：`torch`、`timm.layers.trunc_normal_`、`timm.models.register_model`、`fvcore.nn.flop_count`、本目录 `utils.py`
- 注册机制：`@register_model` 装饰器把 `EfficientViM_M1/M2/M3/M4` 注册进 **timm 的模型注册表**；训练脚本通过 `timm.models.create_model(config.MODEL.NAME, ...)` 按名字构建（`main.py:104`）。因此**必须 import `models` 包完成注册**，且 timm 版本必须与官方一致。
- `models/utils.py`：`timm.layers.SqueezeExcite`（PatchMerging 中使用）；其余为纯 torch 模块。
- **HSM-SSD 核心（`HSMSSD` 类）是纯 PyTorch 实现**：Conv1d/Conv2d、`softmax`、`split`、矩阵乘 `@`、SiLU——无 Triton、无自定义 CUDA 算子、无 Mamba 官方的 selective_scan 扫描核。MPS 可运行性由标准算子决定（见 §4）。
- FLOPs 统计：模型自带 `flops()` 方法（`EfficientViM.py:172-200`），内部 `copy.deepcopy` + `model.cuda()` + fvcore `flop_count`（基于 TorchScript 追踪）。

### 2.2 数据管线（data/）

- `data/build.py`：`torchvision.datasets/transforms`、`timm.data`（`IMAGENET_DEFAULT_MEAN/STD`、`Mixup`、`create_transform`、`timm.data.transforms._pil_interp`）
- **只支持 ImageNet 格式**（`build.py:117` `raise NotImplementedError("We only support ImageNet Now.")`，`datasets.ImageFolder`）。→ **CIFAR-100 必须在 `src/data/` 自建管线**（torchvision `datasets.CIFAR100` 或转 ImageFolder），官方 data/ 仅作参考。
- `data/cached_image_folder.py`、`data/zipreader.py`：仅 `--zip` 模式使用，依赖 PIL。本项目不用 zip 模式。
- `data/samplers.py`：纯 torch。

### 2.3 训练入口与调用链（main.py）

```
main.py
├── utils/config.py      → yacs, yaml(PyYAML)        # 配置
├── data/build.py        → torchvision, timm.data    # 数据与 Mixup
├── models/              → timm(注册), fvcore        # 模型构建/注册
├── utils/optimizer.py   → 纯 torch.optim            # AdamW/SGD + 按 1 维参数/bias 关闭 weight decay
├── utils/lr_scheduler.py→ timm.scheduler + 本地 cosine_lr.py（timm≠0.4.12 时用本地版）
├── utils/logger.py      → termcolor                 # 日志
├── utils/utils.py       → timm.utils.ModelEma       # checkpoint 存取 + NativeScalerWithGradNormCount(AMP)
├── utils/losses.py      → 纯 torch                  # 蒸馏损失（本项目不用外部教师蒸馏）
└── timm.loss / timm.utils.accuracy / AverageMeter   # 标签平滑 CE / Mixup CE / 精度与统计
    torch.utils.tensorboard.SummaryWriter            # 需要 tensorboard 包
```

- 优化器：`torch.optim.AdamW`（默认）/SGD，纯 torch，无额外依赖。
- 学习率调度：timm 的 `Scheduler` 基类 + 官方自带 cosine 实现；`lr_scheduler.py:19` 有版本分支（`timm.__version__ != "0.4.12"` 时导入本地 cosine_lr）→ 与 timm==0.5.4 兼容。
- checkpoint：`torch.save/torch.load`，含 model/optimizer/lr_scheduler/scaler/EMA；`auto_resume_helper` 扫描 output 目录。
- **MESA**：以 EMA 模型作教师的自蒸馏（训练 25% epoch 后启用），`model_ema.ema` 前向在 `torch.inference_mode()` 下进行——纯标准操作。论文消融对象 HSM 相关模块均在模型内部，与依赖无关。

### 2.4 依赖 → pip 包名对照（import 名 ≠ 包名）

| import 名 | pip 包名 | 说明 |
|---|---|---|
| `torch` / `torchvision` | torch / torchvision | 直接对应 |
| `timm` | timm | 直接对应 |
| `numpy` | numpy | 直接对应 |
| `fvcore` | fvcore | 直接对应 |
| `yacs` | yacs | 直接对应 |
| `yaml` | **PyYAML** | ⚠️ import 名与包名不同 |
| `termcolor` | termcolor | 直接对应 |
| `torch.utils.tensorboard` | **tensorboard** | 由 torch 内置模块转发到第三方包 |
| `PIL` | Pillow | torchvision 传递依赖，无需显式 pin |
| `cv2` | opencv-python | classification 未使用 |

## 3. 依赖分类表

### 必需依赖（构建模型 / CIFAR-100 训练评估的最小集合）

| 包名 | 官方版本 | 实际使用位置 | 用途 | 保留 | 兼容性风险 |
|---|---|---|---|---|---|
| torch | 未列出（官方默认已装） | 全部模块 | 框架本体 | ✅ | 见 §4/§5 版本选择 |
| torchvision | 未列出 | data/build.py | 数据集与图像变换 | ✅ | 与 torch 版本须配套 |
| timm | **==0.5.4** | 模型注册/create_model、layers、data(Mixup/transform)、loss、scheduler、ModelEma、accuracy、AverageMeter | 模型注册表+训练组件 | ✅ 严格 pin | 2022 年包，与新版 torch 组合需冒烟验证；勿升级（会改变注册表/EMA/调度行为） |
| numpy | ==1.25.0 | main.py、cosine_lr.py、zipreader.py | 数值计算 | ✅ 严格 pin | 1.25.0 官方支持 3.9–3.11，**3.11.18 可用**（有 macOS arm64 wheel） |
| fvcore | 未固定 | models/EfficientViM.py（**顶层 import**） | FLOPs 统计 + 模型可 import 的前提 | ✅ | 依赖少量工具包（yacs/termcolor/tqdm/iopath 等），pip 自动解析；flop_count 走 TorchScript，CPU 上统计最稳 |
| yacs | 未固定 | utils/config.py | 配置系统 | ✅ | 纯 Python，无风险 |
| PyYAML | （官方漏写） | utils/config.py `import yaml` | 使 config 模块可导入 | ✅ | 纯 Python，无风险 |
| termcolor | 未固定 | utils/logger.py | 控制台日志着色 | ✅ | 纯 Python，无风险 |

### 可选依赖（特定功能才需要）

| 包名 | 官方版本 | 使用位置 | 用途 | 保留 | 说明 |
|---|---|---|---|---|---|
| tensorboard | 未固定 | main.py `torch.utils.tensorboard` | 训练曲线（Accuracy/val、EMA 曲线） | ✅ 方案 B | 方案 A 可不装（前提是我们的 engine 不在顶层 import SummaryWriter） |
| Pillow | 未列出 | data/zipreader.py、cached_image_folder.py | zip 数据集读取 | ➖ 自动带入 | 仅 torchvision/timm 的传递依赖即可，不显式 pin；本项目不用 zip 模式 |
| accimage | 未列出 | cached_image_folder（try-import） | Pillow 加速后端 | ❌ | 不装自动回退 Pillow，无功能损失 |

### CUDA / Linux 专用依赖（当前 Mac 环境不需要或不兼容）

| 包名 | 官方版本 | 使用位置 | 用途 | 保留 | 说明 |
|---|---|---|---|---|---|
| triton | 未固定 | classification 无 import | CUDA 编译后端 | ❌ | macOS 无此包；即便有也无用 |
| submitit | 未固定 | 无 import | Slurm 集群提交 | ❌ | 本地不需要 |
| （NCCL 后端） | — | main.py:426 `backend='nccl'` | 多卡分布式 | ❌ | 非 pip 包；单机 MPS 不需要，见 §4 |

### 开发辅助依赖

| 包名 | 官方版本 | 使用位置 | 用途 | 保留 |
|---|---|---|---|---|
| pytest | 未固定 | 无（官方自带测试约定） | 本项目 `tests/` 单元测试 | ✅ 方案 B |
| yapf | ==0.40.1 | 无 | 代码格式化 | ❌（如需格式化再单独装） |
| chardet | 未固定 | 无 import | 编码检测 | ❌ |
| packaging | 未固定 | 无直接 import | timm 传递依赖 | ➖ pip 自动解决 |

### 暂不确定

无。所有 classification 文件（19 个 .py + 4 个 .sh）已逐一审查完毕，无未确认 import。

## 4. MPS 兼容性风险分析

### 4.1 三类问题划分

**第一类：仅影响训练速度或资源统计（不影响能否运行/精度）**

| 位置 | 代码 | 问题与建议 |
|---|---|---|
| main.py:282 | `torch.cuda.reset_peak_memory_stats()` | 显存峰值统计，MPS 需换 `torch.mps` 对应 API 或改用 profiler/统一封装 |
| main.py:335, 393 | `torch.cuda.max_memory_allocated()` | 同上；本项目"设备内存"指标改由 `src/evaluation` 统一采集 |
| main.py:320 | `torch.cuda.synchronize()` | 计时同步，MPS 换 `torch.mps.synchronize()` 或省略 |

**第二类：可通过简单设备适配解决（写我们自己的 src 时处理）**

| 位置 | 代码 | 适配方式 |
|---|---|---|
| main.py:117,163；EfficientViM.py:193 | `model.cuda()` | 统一 `device = torch.device("mps")`，`model.to(device)` |
| main.py:283-284, 369-370 | `samples.cuda(non_blocking=True)` | `samples.to(device)`（MPS 上 pin_memory 无收益） |
| utils/utils.py:56, 83 | `torch.cuda.empty_cache()` | `torch.mps.empty_cache()`（torch 2.x 提供） |
| main.py:291, 373 | `torch.cuda.amp.autocast(enabled=...)` | 改 `torch.autocast(device_type=...)`；MPS fp16 autocast 在 torch ≥ 2.3 较稳；CIFAR-100 小图也可直接关闭 AMP 跑 fp32 |
| utils/utils.py:173 | `torch.cuda.amp.GradScaler()` | 改 `torch.amp.GradScaler("mps")`（或 fp32 时不用 scaler） |
| main.py:431, 434-439 | `torch.cuda.manual_seed`、cudnn benchmark/deterministic | MPS 上为无害 no-op，建议用 `torch.manual_seed` 覆盖；cudnn 设置加 `torch.backends.cudnn.is_available()` 守卫 |
| EfficientViM.py:172-200 | `flops()` 内 `model.cuda()` | 官方方法不可改 → 在 `src/evaluation` 自实现 FLOPs 统计（fvcore 在 **CPU** 上计数即可，设备不影响结果） |

**第三类：导致官方代码原样无法在 MPS 运行的问题**

| 位置 | 代码 | 影响 |
|---|---|---|
| main.py:425-427 | `torch.cuda.set_device(rank)` + `dist.init_process_group(backend='nccl')` **无条件执行** | 官方入口在没有 NVIDIA GPU 的机器上**必然崩溃**——无论训练还是 `--eval`。这不是可选项，是硬性前提 |
| main.py:110, 222 等 | 函数体内直接用 `dist.get_rank()` | 依赖 `__main__` 中初始化好的进程组，单机非分布式路径不存在 |
| data/build.py:47, 51-52 | `dist.get_rank()`/`get_world_size()` 无条件调用 + 强制 `DistributedSampler` | DataLoader 构建必须先有进程组 |
| utils/utils.py:145-150 | `reduce_tensor` 无条件 `dist.all_reduce` | 验证精度必须走分布式聚合 |
| data/build.py:98-117 | 仅支持 ImageNet ImageFolder | CIFAR-100 无法直接喂数据 |

**结论**：官方 `main.py` 是"多卡 NCCL + ImageNet"专用入口，Mac/MPS 上应**不使用官方训练入口**，而是以官方模块为参照，在 `src/engine`（单设备训练循环）、`src/data`（CIFAR-100 管线）、`src/evaluation`（指标采集）中重新组织；`official/` 仅引用其模型定义、超参默认值与注册机制。这不是"删功能"，而是课程项目本来要求的"自己编写和适配的代码"。

### 4.2 算子级 MPS 覆盖（EfficientViM 前向涉及的全部算子）

Conv1d/Conv2d（含分组卷积）、BatchNorm1d/2d、SiLU、sigmoid、softmax、matmul(`@`)、`transpose`、`split`、`view/flatten/contiguous`、`mean/var/sqrt`、`adaptive_avg_pool2d` —— **均有 MPS 实现**，且**无任何 Triton/自定义 CUDA 核**（HSM-SSD 用 `x @ AB.transpose(-2,-1)` 与 `h @ C` 的矩阵乘形式实现状态空间，天然跨设备）。

唯一需冒烟验证的低风险点：
- `adaptive_avg_pool1d`（`EfficientViM.py:215`，输出尺寸=1）：MPS 内核覆盖存在版本差异；若报"not implemented"，其输出尺寸=1 时数学上等价于 `x.mean(dim=-1)`（池化核覆盖全长），在 `src/models` 的适配版中可无损替换。**验证阶段优先直接测原算子**，报错再替换。

### 4.3 AMP 建议

MPS autocast(fp16) 在 torch ≥ 2.3 可用但成熟度一般；EfficientViM-M1 在 CIFAR-100 上模型很小（约 30M 级参数以下、输入 32×32），**建议默认 fp32 训练**（可复现性更好、数值稳定），对比实验的"训练时间"指标在相同精度设置下才公平。如需测吞吐，再单独开 AMP 对比。

## 5. 方案 A：最小运行依赖

> 目标：构建模型、加载 CIFAR-100、完成训练与评估循环所需。

```text
# 框架（macOS arm64 PyPI 轮子 = CPU + MPS，无 CUDA 组件）
torch>=2.3
torchvision        # 与 torch 同系列配套版本

# 与官方一致的 pin（复现保真）
numpy==1.25.0      # Python 3.11 兼容（官方支持 3.9–3.11）
timm==0.5.4        # 模型注册表 / Mixup / 损失 / 调度器 / EMA，版本敏感，勿升级

# 官方代码实际需要但官方清单遗漏/未 pin 的
PyYAML             # utils/config.py 顶层 import yaml
yacs               # 配置系统
termcolor          # 日志着色
fvcore             # 模型文件顶层 import（FLOPs 统计）
```

**PyTorch 版本选择依据**：
1. **不照搬官方**——官方 requirements 根本未列 torch（默认集群预装），无从照搬。
2. 选 **torch ≥ 2.3 的最新稳定版**：`torch.autocast(device_type="mps")`、`torch.amp.GradScaler("mps")`、`torch.mps.empty_cache()/synchronize()` 等 MPS 资源 API 在 2.3+ 才较完整；PyPI 的 macOS arm64 轮子**本身就是 CPU+MPS 版**，`pip install torch` 不会拉任何 CUDA 组件。
3. torchvision 安装**与 torch 同版本系列**的配套版（uv 会自动解析配套约束）。
4. 潜在风险：timm==0.5.4（2022-02）与最新 torch 的组合超出官方测试矩阵，属"低风险未验证"——按 §7 冒烟测试验证；若 `create_model`/`ModelEma`/`CosineLRScheduler` 出现 API 不兼容，优先在 `src/` 内做最小适配而非更换版本。

## 6. 方案 B：完整实验依赖

> = 方案 A + 日志、测试与实验支撑。

```text
# —— 方案 A 全部 ——
torch>=2.3
torchvision
numpy==1.25.0
timm==0.5.4
PyYAML
yacs
termcolor
fvcore

# 训练监控
tensorboard         # torch.utils.tensorboard.SummaryWriter 需要它（Accuracy/val、EMA 曲线）

# 测试
pytest              # tests/ 单元测试
```

说明：
- **参数量统计**：`sum(p.numel())`，纯 torch，无额外包。
- **FLOPs**：fvcore 已在方案 A（模型顶层 import 顺带满足），在 CPU 上统计。
- **训练时间 / 设备内存**：`time` + `torch.mps` API，无额外包。
- **不引入**：tensorboardX（未用）、opencv-python（classification 未用）、yapf/chardet/submitit/triton（见 §3）。

## 7. 安装顺序与验证计划（确认后执行）

```bash
cd ~/Desktop/efficientViM/efficientViM-reproduction
source .venv/bin/activate

# 1) 一次性安装（uv 解析器保证 numpy==1.25.0 / timm==0.5.4 不被升级）
uv pip install "torch>=2.3" torchvision "numpy==1.25.0" "timm==0.5.4" PyYAML yacs termcolor fvcore tensorboard pytest
# 若 PyPI 直连过慢/超时 → 经确认后改用国内镜像（如清华源）重试

# 2) 版本落盘核验
uv pip list | grep -E "torch|numpy|timm|fvcore|yacs"
```

**验证计划（均不训练，只冒烟）**：
1. 环境自检：`torch.backends.mps.is_available()` 为 True；打印 torch/torchvision/numpy/timm 版本。
2. 模型构建：把 `official/classification` 加入 `sys.path` 后 `import models`（触发 timm 注册）→ `create_model("EfficientViM_M1", num_classes=100)` 成功。
3. CPU 前向/反向：`EfficientViM_M1` 输入 `(2,3,64,64)` 前向 + 反向无异常（64 可整除 16，适配 Stem 4 次 /2 下采样与 PatchMerging）。
4. MPS 前向/反向：同上在 `torch.device("mps")` 上执行——**重点观察 `adaptive_avg_pool1d`**（§4.2）。
5. FLOPs 统计：fvcore 在 CPU 上对 `EfficientViM_M1` 计数成功。
6. timm 训练组件：`Mixup`、`create_transform`、`LabelSmoothingCrossEntropy`、`ModelEma`、`CosineLRScheduler` 构建成功。
7. `pytest tests/`（届时补写的形状/前向单测）全部通过。

全部通过后才进入下一阶段：实现 `src/models`（含 HSM 消融开关）与 `src/data`（CIFAR-100）。

---

*本报告第 1–7 节为只读审计结果（安装前）；第 8 节为安装后的实际结果记录。*

## 8. 安装与验证结果（2026-11-04 补充）

### 8.1 实际安装组合（方案 B 执行结果）

| 包 | 计划 | 实际安装 | 变化 |
|---|---|---|---|
| torch | ≥2.3 最新稳定（解析得 2.15.0） | **2.8.0** | ⚠️ 降级，见 8.2 |
| torchvision | 与 torch 配套（解析得 0.29.2） | **0.23.0** | ⚠️ 随 torch 降级 |
| numpy / timm | ==1.25.0 / ==0.5.4 | 1.25.0 / 0.5.4 | 与官方 pin 一致 |
| PyYAML / yacs / termcolor | 当前稳定版 | 6.0.3 / 0.1.8 / 3.3.0 | 如计划 |
| fvcore / tensorboard / pytest | 当前稳定版 | 0.1.5.post20221221 / 2.21.0 / 9.2.0 | 如计划 |

uv 解析一次通过，无依赖冲突。完整清单见 `docs/environment.md`。

### 8.2 验证过程中的两个环境问题与处置

**问题 1（已处置）：torch 2.15.0 MPS 原生崩溃**
- 现象：模型 MPS 前向时进程原生 abort，`NSInvalidArgumentException: -[MPSNDArray arrayViewWithShape:strides:]: unrecognized selector`
- 定位（`scripts/mps_probe.py` 逐算子探针）：2D matmul ✓、连续 3D bmm ✓、**转置非连续 3D bmm（HSMSSD 的 `x @ AB.transpose(-2,-1)` 模式）✗ 崩溃**
- 定性：torch 2.15.0 的 MPS 后端使用了 macOS 14.6 系统 Metal 框架不存在的 API（ABI 不匹配），属**设备兼容问题**，非代码问题；绕过单个算子不可靠
- 处置：降级 torch==2.8.0 / torchvision==0.23.0（对 macOS 14 支持成熟），探针 6/6 通过

**问题 2（已决策）：timm==0.5.4 与官方代码矛盾**
- 现象：官方模型文件 `from timm.layers import ...` 在 timm 0.5.4 下 `ModuleNotFoundError`（0.5.4 无 `timm.layers`，等价物为 `timm.models.layers`；`timm.layers` 需 timm ≥ 0.6.13）
- 定性：**官方 requirements 与官方代码自相矛盾**（官方清单陈旧），非安装问题、非设备问题
- 决策：保持 timm==0.5.4（遵守官方 pin 与既定约束）；`official/` 不动，`src/models` 适配副本改 2 行 import
- 验证：冒烟测试用 `sys.modules` 运行时别名垫片（不修改任何文件）完成官方模块注册，证明**除这条 import 路径外，官方模型代码与 timm 0.5.4 完全兼容**

### 8.3 冒烟测试最终结果（9 项，详见 docs/environment.md）

1. 版本检查 ✓ 2. MPS 可用 ✓ 3. 官方模型注册（垫片）✓ 4. `EfficientViM_M1` 构建成功（**5.81M 参数 @ 100 类**）✓ 5. CPU 前向反向 ✓ 6. MPS 前向反向 ✓（**审计低风险点 `adaptive_avg_pool1d` 确认原生支持**，等价替换方案无需启用）7. fvcore FLOPs ✓（34.5 MFLOPs @ 64×64，无未覆盖算子）8. timm 训练组件（transform/Mixup/损失×2/EMA/cosine/accuracy/AverageMeter）✓ 9. pytest：tests/ 暂无测试，跳过

### 8.4 对第 5–6 节依赖方案的修订

最终 requirements.txt 以 §8.1 实际版本为准（torch 固定 2.8.0、torchvision 0.23.0）；其余与方案 B 一致。本次安装修改了项目根 `requirements.txt`、新增 `docs/environment.md`、`scripts/smoke_test.py`、`scripts/mps_probe.py`，未修改 `official/` 任何文件。
