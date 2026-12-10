"""依赖安装冒烟测试（方案 B 验证）。

用途：验证 .venv 中的依赖组合能支撑本项目（模型注册、CPU/MPS 前向反向、
FLOPs 统计、timm 训练组件）。不下载任何数据集、不进行正式训练。

用法：source .venv/bin/activate && python scripts/smoke_test.py
退出码：0 = 全部通过；1 = 存在失败项（详见输出）。
"""
import sys
import time
import traceback
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
OFFICIAL_CLASSIFICATION = PROJ / "official" / "classification"

RESULTS = []


def step(name, critical=True):
    """装饰器：执行测试步骤并记录通过/失败。"""
    def deco(fn):
        def wrapper():
            t0 = time.time()
            try:
                detail = fn()
                RESULTS.append((name, "PASS", detail, critical))
                print(f"[PASS] {name}" + (f"  -- {detail}" if detail else ""))
            except Exception:
                RESULTS.append((name, "FAIL", traceback.format_exc(), critical))
                print(f"[FAIL] {name}")
                traceback.print_exc()
            finally:
                print(f"       ({time.time() - t0:.1f}s)\n")
        return wrapper
    return deco


# ---------------------------------------------------------------- 步骤 1/2
@step("1. 版本检查")
def check_versions():
    import torch
    import torchvision
    import numpy
    import timm

    print(f"    python   : {sys.version.split()[0]}  ({sys.executable})")
    print(f"    torch    : {torch.__version__}")
    print(f"    torchvision: {torchvision.__version__}")
    print(f"    numpy    : {numpy.__version__}")
    print(f"    timm     : {timm.__version__}")
    assert sys.version.startswith("3.11"), f"Python 版本应为 3.11.x, 实际 {sys.version}"
    assert numpy.__version__ == "1.25.0", f"numpy 应为 1.25.0, 实际 {numpy.__version__}"
    assert timm.__version__ == "0.5.4", f"timm 应为 0.5.4, 实际 {timm.__version__}"
    return "全部符合约定版本"


@step("2. MPS 可用性")
def check_mps():
    import torch
    assert torch.backends.mps.is_available(), "torch.backends.mps.is_available() 为 False"
    assert torch.backends.mps.is_built(), "当前 torch 构建不含 MPS"
    x = torch.randn(4, 8, device="mps") @ torch.randn(8, 4, device="mps")
    assert x.shape == (4, 4) and x.isfinite().all()
    import torch.mps as tmps
    mps_api = {k for k in ("empty_cache", "synchronize", "current_allocated_memory") if hasattr(tmps, k)}
    print(f"    torch.mps 可用 API: {sorted(mps_api)}")
    return f"MPS 后端可用; {mps_api}"


# ---------------------------------------------------------------- 步骤 3/4
@step("3. 官方模型注册（import models）")
def check_registry():
    sys.path.insert(0, str(OFFICIAL_CLASSIFICATION))
    from timm.models.registry import is_model
    note = "直接 import 成功"
    try:
        import models  # noqa: F401  触发 @register_model
    except ModuleNotFoundError as e:
        if e.name != "timm.layers":
            raise
        # 已知矛盾（决策：保持 timm==0.5.4）：官方代码 import timm.layers（需 timm>=0.6.13），
        # 而 0.5.4 中等价模块为 timm.models.layers。此处用运行时别名垫片（sys.modules，
        # 不修改任何文件）验证：官方代码与 0.5.4 的唯一不兼容点就是这条 import 路径。
        import timm.models.layers as tml
        sys.modules.setdefault("timm.layers", tml)
        import models  # noqa: F401
        note = ("官方代码直接 import 失败(timm.layers 不存在于 0.5.4)，经运行时别名垫片"
                "(timm.layers -> timm.models.layers，未修改任何文件)后注册成功；"
                "下一阶段 src/models 改 2 行 import 即可适配")
    names = ["EfficientViM_M1", "EfficientViM_M2", "EfficientViM_M3", "EfficientViM_M4"]
    missing = [n for n in names if not is_model(n)]
    assert not missing, f"注册表缺少: {missing}"
    return f"{note}; 已注册: {names}"


@step("4. create_model 构建 EfficientViM_M1")
def check_create_model():
    from timm.models import create_model
    model = create_model("EfficientViM_M1", num_classes=100)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    参数量: {n_params / 1e6:.2f}M")
    assert 0.1 < n_params / 1e6 < 100, "参数量异常"
    return f"构建成功, {n_params / 1e6:.2f}M 参数"


# ---------------------------------------------------------------- 步骤 5/6/7
def _forward_backward(model, device):
    import torch
    import torch.nn as nn
    x = torch.randn(2, 3, 64, 64, device=device)
    target = torch.randint(0, 100, (2,), device=device)
    out = model(x)
    assert out.shape == (2, 100), f"输出形状错误: {tuple(out.shape)}"
    loss = nn.functional.cross_entropy(out, target)
    loss.backward()
    n_grad = sum(1 for p in model.parameters() if p.grad is not None)
    assert n_grad > 0, "没有任何梯度"
    return f"out={tuple(out.shape)}, loss={loss.item():.4f}, {n_grad} 个参数有梯度"


@step("5. 逐 stage 前向尺寸（结构留痕）")
def check_stage_shapes():
    """逐模块 forward hook 记录输入/输出张量尺寸，作为模型结构留痕
    （指导书实验记录"输出形状"；64×64 输入下 stem→stage1→stage2→stage3）。"""
    import torch
    from timm.models import create_model

    model = create_model("EfficientViM_M1", num_classes=100).eval()
    hooks, trace = [], []

    def _record(tag, m):
        def hook(_mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            trace.append((tag, tuple(inp[0].shape), tuple(o.shape)))
        hooks.append(m.register_forward_hook(hook))

    _record("patch_embed (Stem)", model.patch_embed)
    for i, st in enumerate(model.stages):
        _record(f"stage{i + 1}", st)
    with torch.no_grad():
        out = model(torch.randn(2, 3, 64, 64))
    for h in hooks:
        h.remove()
    for tag, si, so in trace:
        print(f"    {tag:18s} {si} -> {so}")
    assert out.shape == (2, 100), f"输出形状错误: {tuple(out.shape)}"
    assert len(trace) == 4, f"应记录 stem+3 stage 共 4 条，实际 {len(trace)}"
    return f"{len(trace)} 个模块已留痕"


@step("6. CPU 前向 + 反向 (2,3,64,64)")
def check_cpu():
    from timm.models import create_model
    model = create_model("EfficientViM_M1", num_classes=100).train()
    return _forward_backward(model, "cpu")


@step("7. MPS 前向 + 反向 (2,3,64,64)")
def check_mps_forward():
    from timm.models import create_model
    import torch
    # 先单独探测风险算子,便于失败时定位
    try:
        t = torch.randn(2, 32, 16, device="mps")
        torch.nn.functional.adaptive_avg_pool1d(t, 1)
        print("    [探测] adaptive_avg_pool1d on MPS: 原生支持")
    except Exception as e:
        print(f"    [探测] adaptive_avg_pool1d on MPS 失败: {e}")
        print("           -> 届时在 src/models 中用 x.mean(dim=-1) 等价替换")
    model = create_model("EfficientViM_M1", num_classes=100).train().to("mps")
    detail = _forward_backward(model, "mps")
    torch.mps.synchronize() if hasattr(torch.mps, "synchronize") else None
    return detail


# ---------------------------------------------------------------- 步骤 8/9
@step("8. fvcore FLOPs 统计 (CPU)")
def check_flops():
    """复刻官方 EfficientViM.flops() 逻辑但在 CPU 上执行(官方方法内部
    硬编码 model.cuda(), 在本机不可用; 统计结果与设备无关)."""
    import copy
    import torch
    from fvcore.nn import flop_count
    from timm.models import create_model

    model = copy.deepcopy(create_model("EfficientViM_M1", num_classes=100)).eval()
    supported_ops = {
        "aten::silu": None, "aten::neg": None, "aten::exp": None, "aten::flip": None,
        "aten::softmax": None, "aten::sigmoid": None, "aten::mul": None, "aten::add": None,
        "aten::mean": None, "aten::var": None, "aten::sub": None, "aten::sqrt": None,
        "aten::div": None, "aten::rsub": None, "aten::adaptive_avg_pool1d": None,
    }
    x = torch.randn(1, 3, 64, 64)
    gflops, unsupported = flop_count(model=model, inputs=(x,), supported_ops=supported_ops)
    total = sum(gflops.values()) * 1e9
    print(f"    FLOPs: {total / 1e6:.1f} MFLOPs @ 64x64, 未覆盖算子: {dict(unsupported) or '无'}")
    assert total > 0
    return f"{total / 1e6:.1f} MFLOPs"


@step("9. timm 训练组件")
def check_timm_components():
    import torch
    from timm.data import Mixup, create_transform
    from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
    from timm.scheduler.cosine_lr import CosineLRScheduler
    from timm.utils import ModelEma, accuracy, AverageMeter

    # 数据增强与变换
    tf = create_transform(input_size=64, is_training=True)
    mixup = Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, label_smoothing=0.1, num_classes=100)
    x = torch.rand(4, 3, 64, 64)
    y = torch.randint(0, 100, (4,))
    xs, ys = mixup(x, y)
    assert ys.shape == (4, 100)
    # 损失：LabelSmoothingCrossEntropy 接收整数标签；SoftTargetCrossEntropy 接收 Mixup 软标签
    crit = LabelSmoothingCrossEntropy(smoothing=0.1)(torch.randn(4, 100), y)
    crit2 = SoftTargetCrossEntropy()(torch.randn(4, 100), ys)
    # EMA
    model = torch.nn.Linear(8, 100)
    ema = ModelEma(model, decay=0.9995, device="", resume="")
    # 调度器
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    sched = CosineLRScheduler(opt, t_initial=100, lr_min=2e-5, warmup_lr_init=2e-6, warmup_t=10)
    # 精度与统计
    out = torch.randn(4, 100)
    tgt = torch.randint(0, 100, (4,))
    acc1, acc5 = accuracy(out, tgt, topk=(1, 5))
    m = AverageMeter()
    m.update(0.5, 4)
    assert ys.dtype == torch.float32
    return f"transform/Mixup/2×loss/EMA/cosine调度/accuracy/AverageMeter 全部构建并运行成功"


# ---------------------------------------------------------------- 步骤 10
@step("10. pytest 已有测试", critical=False)
def check_pytest():
    tests = sorted((PROJ / "tests").glob("test_*.py"))
    if not tests:
        print("    tests/ 下暂无测试文件, 跳过(非失败)")
        return "无测试文件, 跳过"
    import pytest
    rc = pytest.main(["-v", str(PROJ / "tests")])
    assert rc == 0, f"pytest 退出码 {rc}"
    return f"运行 {len(tests)} 个测试文件"


def main():
    print(f"项目根目录: {PROJ}\n")
    for fn in (check_versions, check_mps, check_registry, check_create_model,
               check_stage_shapes, check_cpu, check_mps_forward, check_flops,
               check_timm_components, check_pytest):
        fn()

    failed = [r for r in RESULTS if r[1] == "FAIL"]
    print("=" * 60)
    for name, status, detail, critical in RESULTS:
        mark = "✓" if status == "PASS" else "✗"
        print(f"  {mark} {name}")
    print("=" * 60)
    critical_failed = [r for r in failed if r[3]]
    if critical_failed:
        print(f"结果: {len(critical_failed)} 个关键步骤失败 -> 退出码 1")
        for name, _, tb, _ in critical_failed:
            print(f"\n===== {name} 完整报错 =====\n{tb}")
        sys.exit(1)
    print(f"结果: 全部关键步骤通过 ({len(failed)} 个非关键失败)")


if __name__ == "__main__":
    main()
