# 实际安装环境记录

- 记录日期：2026-11-04
- 硬件与系统：MacBook（Apple Silicon, arm64），macOS 14.6.1 (23G93)，无 NVIDIA GPU
- 训练设备：PyTorch MPS 后端（fp32）
- Python：3.11.18（uv 管理，位于 `~/.local/share/uv/python/cpython-3.11.18-macos-aarch64-none/`）
- 虚拟环境：项目根 `.venv/`（uv venv 创建）
- 包管理：uv 0.13.6
- 虚拟环境激活：`source .venv/bin/activate`

## 顶层依赖（requirements.txt 已固定版本）

| 包 | 版本 | 说明 |
|---|---|---|
| torch | 2.8.0 | CPU+MPS 构建；见下方"版本决策"① |
| torchvision | 0.23.0 | 与 torch 2.8.0 配套 |
| numpy | 1.25.0 | 官方 pin（支持 Python 3.9–3.11） |
| timm | 0.5.4 | 官方 pin；见"版本决策"② |
| fvcore | 0.1.5.post20221221 | FLOPs 统计（官方模型文件顶层依赖） |
| PyYAML | 6.0.3 | 官方 requirements 遗漏，实际必需 |
| yacs | 0.1.8 | 配置系统 |
| termcolor | 3.3.0 | 日志着色 |
| tensorboard | 2.21.0 | `torch.utils.tensorboard` 后端 |
| pytest | 9.2.0 | 单元测试 |

主要传递依赖：pillow 13.0.0、iopath 0.1.10、portalocker 4.4.2、tqdm 4.70.1、packaging 26.3、setuptools 84.2.1、sympy、networkx、grpcio、protobuf、werkzeug、markdown 等（完整清单可用 `uv pip list` 查看）。

未安装：triton、CUDA/NCCL 组件、opencv-python、submitit、tensorboardX、yapf、chardet（依赖审计确认 classification 均未使用）。

## 版本决策记录

### ① torch 2.15.0 → 2.8.0（MPS 原生崩溃降级）

初始按"最新稳定版"安装 torch 2.15.0 / torchvision 0.29.2。MPS 最小探针（`scripts/mps_probe.py`）定位到：

- 2D matmul：通过
- 3D 连续 bmm：通过
- **3D matmul @ 转置非连续操作数（`(2,8,16) @ (2,4,16).transpose(-2,-1)`，即 HSMSSD 的 `x @ AB.transpose(-2,-1)` 模式）：原生崩溃**
  - 崩溃形态：进程直接 abort（非 Python 异常），系统日志
    `NSInvalidArgumentException: -[MPSNDArray arrayViewWithShape:strides:]: unrecognized selector`
  - 结论：torch 2.15.0 的 MPS 后端调用了 macOS 14.6 系统 Metal/MPSNDArray 框架不存在的 API，
    属 torch 版本与 macOS 版本的 ABI 不匹配，个别算子绕过不可靠 → 降级 torch。

降级 torch==2.8.0 / torchvision==0.23.0 后：探针 6/6 全过（含转置 bmm、bmm 反向、
adaptive_avg_pool1d、BatchNorm1d），模型 MPS 前向+反向通过。

### ② timm==0.5.4 与官方代码的矛盾（已决策：保持 0.5.4）

- 官方 requirements：`timm==0.5.4`
- 官方模型代码：`models/EfficientViM.py:7`、`models/utils.py:3` 顶层
  `from timm.layers import trunc_normal_ / SqueezeExcite`
- 实测：timm 0.5.4 顶层**没有** `timm.layers`（等价模块为 `timm.models.layers`，
  trunc_normal_ 与 SqueezeExcite 均在其中导出）；`timm.layers` 自 timm 0.6.13（2023-04）引入。
- 结论：官方 requirements 与官方代码自相矛盾（清单陈旧），作者实际运行环境必为 timm ≥ 0.6.13。
- 决策（2026-11-04）：**保持 timm==0.5.4**；下一阶段在 `src/models` 适配副本中把这两行 import
  改为 `timm.models.layers`，`official/` 保持原样。
- 验证：冒烟测试中用运行时别名垫片（`sys.modules['timm.layers'] = timm.models.layers`，
  不修改任何文件）完成官方模块注册，证明除 import 路径外官方代码与 0.5.4 完全兼容。

## 冒烟测试结果（scripts/smoke_test.py，2026-11-04）

| # | 测试项 | 结果 |
|---|---|---|
| 1 | 版本检查（py3.11.18 / torch2.8.0 / tv0.23.0 / numpy1.25.0 / timm0.5.4） | PASS |
| 2 | MPS 可用性（is_available/is_built；torch.mps API: empty_cache/synchronize/current_allocated_memory） | PASS |
| 3 | 官方模型注册（经别名垫片，EfficientViM_M1–M4 进入 timm 注册表） | PASS |
| 4 | `create_model("EfficientViM_M1", num_classes=100)` 构建，**5.81M 参数** | PASS |
| 5 | CPU 前向+反向 (2,3,64,64)：out=(2,100)，193 个参数有梯度 | PASS |
| 6 | MPS 前向+反向 (2,3,64,64)：通过；**adaptive_avg_pool1d 原生支持**（审计中的低风险点解除） | PASS |
| 7 | fvcore FLOPs（CPU）：**34.5 MFLOPs @ 64×64**，无未覆盖算子 | PASS |
| 8 | timm 组件：create_transform / Mixup / 两种损失 / ModelEma / CosineLRScheduler / accuracy / AverageMeter | PASS |
| 9 | pytest：tests/ 暂无测试文件，跳过（非失败） | — |

运行方式：`source .venv/bin/activate && python scripts/smoke_test.py`

## 遗留事项

1. 官方 `classification/main.py` 为 NCCL 多卡专用入口，本机不可运行（预期内）；
   训练/评估将在 `src/engine`、`src/evaluation` 重新实现。
2. `adaptive_avg_pool1d` 的 `x.mean(dim=-1)` 等价替换方案无需启用（MPS 原生支持）。
3. 默认 fp32 训练（可复现性优先）；AMP 对比实验留待后续可选。
