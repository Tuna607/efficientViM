"""Task 1 验收测试（docs/model-design.md §5，T1–T11）。

运行：pytest tests/ -v
约束核对（§5 总验收）：git diff official/ 为空；requirements.txt 未变。
"""

import torch
import torch.nn.functional as F
import pytest

from src.models import build_model
from src.models.efficientvim import EfficientViM_M1

# 官方模型包：conftest.py 已注入 official/classification 到 sys.path 并设 timm.layers 别名垫片
import models as official_models  # noqa: E402  (official/classification/models)

MPS_AVAILABLE = torch.backends.mps.is_available()
SEED = 42


def _m1(**kwargs):
    return build_model("efficientvim_m1", num_classes=100, **kwargs)


def _count_params(model):
    return sum(p.numel() for p in model.parameters())


def _mixer_param_count(model):
    """所有 HSMSSD 混合器的参数总量（T10 自动核算用）。"""
    total = 0
    for name, module in model.named_modules():
        if name.endswith(".mixer") and module is not None:
            total += sum(p.numel() for p in module.parameters())
    return total


# ---------- T1 模型创建 ----------

def test_t1_build_all_variants():
    for name in ("efficientvim_m1", "efficientvim_m2", "efficientvim_m3", "efficientvim_m4"):
        model = build_model(name, num_classes=100)
        assert isinstance(model, torch.nn.Module)


def test_t1_invalid_model_name_raises():
    with pytest.raises(ValueError):
        build_model("efficientvim_m5")
    with pytest.raises(ValueError):
        build_model("unknown_net")


def test_t1_invalid_hsm_mode_raises():
    with pytest.raises(ValueError):
        _m1(hsm_mode="bad_mode")


def test_t1_pretrained_rejected_for_efficientvim():
    with pytest.raises(ValueError):
        _m1(pretrained=True)


# ---------- T2 输入输出形状 ----------

@pytest.mark.parametrize("size", [64, 96, 224])
def test_t2_io_shapes(size):
    model = _m1().eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, size, size))
    assert out.shape == (2, 100)


# ---------- T3 CPU 前向 ----------

def test_t3_cpu_forward_finite_and_deterministic():
    model = _m1().eval()
    x = torch.randn(2, 3, 96, 96)
    with torch.no_grad():
        y1 = model(x)
        y2 = model(x)
    assert torch.isfinite(y1).all(), "输出含 NaN/Inf"
    assert torch.equal(y1, y2), "eval 模式两次前向结果不一致"


# ---------- T4 MPS 前向 ----------

@pytest.mark.skipif(not MPS_AVAILABLE, reason="本机无 MPS 后端")
def test_t4_mps_forward():
    model = _m1().to("mps").eval()
    x = torch.randn(2, 3, 96, 96, device="mps")
    with torch.no_grad():
        out = model(x)
    torch.mps.synchronize()
    assert out.shape == (2, 100)
    assert torch.isfinite(out.float().cpu()).all()


# ---------- T5 反向传播 ----------

def test_t5_backward_grad_coverage():
    model = _m1().train()
    x = torch.randn(2, 3, 96, 96)  # batch>=2，规避 BN 在 1x1 空间 + batch=1 的已知限制
    target = torch.randint(0, 100, (2,))
    loss = F.cross_entropy(model(x), target)
    loss.backward()

    params = [p for p in model.parameters() if p.requires_grad]
    grads = [p.grad for p in params]
    ratio = sum(g is not None for g in grads) / len(grads)
    assert ratio > 0.98, f"可训练参数中有梯度比例仅 {ratio:.3f}"

    for p, g in zip(params, grads):
        if g is not None:
            assert torch.isfinite(g).all(), "存在非有限梯度"

    # LayerScale alpha 与多尺度融合 weights 均有梯度
    assert model.stages[0].blocks[0].alpha.grad is not None
    assert model.weights.grad is not None


# ---------- T6 参数量一致性 ----------

def test_t6_param_parity_with_official():
    official = official_models.EfficientViM_M1(num_classes=100)
    adapted = _m1()

    sd_official = official.state_dict()
    sd_adapted = adapted.state_dict()
    assert list(sd_official.keys()) == list(sd_adapted.keys()), "state_dict 键名不一致"
    for key in sd_official:
        assert sd_official[key].shape == sd_adapted[key].shape, f"形状不一致: {key}"
    assert _count_params(official) == _count_params(adapted)


# ---------- T7 等价性（核心） ----------

def test_t7_equivalence_same_seed():
    torch.manual_seed(SEED)
    official = official_models.EfficientViM_M1(num_classes=100).eval()
    torch.manual_seed(SEED)
    adapted = _m1().eval()

    x = torch.randn(2, 3, 96, 96)
    with torch.no_grad():
        out_official = official(x)
        out_adapted = adapted(x)
    assert torch.allclose(out_official, out_adapted, atol=1e-6), \
        "同种子初始化下适配版与官方版输出不一致"

    # 官方 state_dict 严格载入适配版
    adapted2 = _m1().eval()
    adapted2.load_state_dict(official.state_dict(), strict=True)
    with torch.no_grad():
        out_adapted2 = adapted2(x)
    assert torch.allclose(out_official, out_adapted2, atol=1e-6), \
        "官方权重载入适配版后输出不一致"


# ---------- T8 保存/加载 ----------

def test_t8_save_load_roundtrip(tmp_path):
    model = _m1().eval()
    x = torch.randn(1, 3, 96, 96)
    with torch.no_grad():
        ref = model(x)

    ckpt = tmp_path / "efficientvim_m1.pt"
    torch.save(model.state_dict(), ckpt)

    fresh = _m1().eval()
    fresh.load_state_dict(torch.load(ckpt), strict=True)
    with torch.no_grad():
        out = fresh(x)
    assert torch.equal(ref, out), "保存后重新加载，同输入输出不一致"


# ---------- T9 CPU/MPS 一致性 ----------
# 注：初始化态下（eval 模式）CPU/MPS 输出发散，机制（实测定位）：
# 官方 _init_weights 将所有 BN γ 置 1（覆盖 bn_weight_init=0），LayerScale
# alpha=1e-4→sigmoid≈0.5 及 conv 链增益使 **eval 模式**（fresh running 统计
# 未校准）激活从 ~0.14 逐级衰减至 1e-9，LN 归一化将 ULP 级设备舍入差放大为
# ~10% 相对差（train 模式下 batch 统计每层重归一化，激活保持 O(1)，无此问题）。
# 官方模型同条件完全一样，消融 α 模型（无 HSMSSD）逐位一致——非适配引入。
# 故本用例先短暂训练使统计校准/脱离退化区，再以 atol=1e-3 比较：
# 实测 warmup 后 CPU/MPS 输出逐位一致（maxdiff=0, cos≈1.0）。

@pytest.mark.skipif(not MPS_AVAILABLE, reason="本机无 MPS 后端")
def test_t9_cpu_mps_consistency():
    torch.manual_seed(SEED)
    model_cpu = _m1().train()
    opt = torch.optim.SGD(model_cpu.parameters(), lr=0.05)
    x_train = torch.randn(8, 3, 96, 96)
    y_train = torch.randint(0, 100, (8,))
    for _ in range(30):
        opt.zero_grad()
        F.cross_entropy(model_cpu(x_train), y_train).backward()
        opt.step()
    model_cpu.eval()

    x_cpu = x_train[:2]
    with torch.no_grad():
        ref = model_cpu(x_cpu)
    assert ref.std() > 0.1, "warmup 未使模型脱离初始化退化区，比较无意义"

    model_mps = _m1().to("mps")
    model_mps.load_state_dict(model_cpu.state_dict())
    model_mps.eval()
    with torch.no_grad():
        out = model_mps(x_cpu.to("mps")).float().cpu()
    assert torch.allclose(ref, out, atol=1e-3), "CPU 与 MPS 输出差异超过 fp32 容差"


# ---------- T10 消融模式 ----------

def test_t10_ablation_none():
    full = _m1()
    none_model = _m1(hsm_mode="none")

    full_params = _count_params(full)
    none_params = _count_params(none_model)
    assert none_params < full_params
    # 参数量差值 == HSMSSD 参数量（自动核算）
    assert full_params - none_params == _mixer_param_count(full)

    # 前向 + 反向
    x = torch.randn(2, 3, 96, 96)
    target = torch.randint(0, 100, (2,))
    loss = F.cross_entropy(none_model(x), target)
    loss.backward()
    assert torch.isfinite(loss)


def test_t10_ablation_uniform_state():
    uniform = _m1(hsm_mode="uniform_state")
    hierarchical = _m1()

    # β 生效：所有 block 的 mixer state_dim 统一为默认值 9
    for stage in uniform.stages:
        for blk in stage.blocks:
            assert blk.mixer is not None
            assert blk.mixer.state_dim == 9

    x = torch.randn(2, 3, 96, 96)
    target = torch.randint(0, 100, (2,))
    loss = F.cross_entropy(uniform(x), target)
    loss.backward()
    assert torch.isfinite(loss)

    # β 改变了参数构成（与层级化配置不同），且 uniform_state_dim 可覆盖
    assert _count_params(uniform) != _count_params(hierarchical)
    uniform49 = _m1(hsm_mode="uniform_state", uniform_state_dim=49)
    for stage in uniform49.stages:
        for blk in stage.blocks:
            assert blk.mixer.state_dim == 49


# ---------- T11 基线 ----------

def test_t11_baselines():
    for name in ("resnet18", "mobilenetv3_small"):
        model = build_model(name, num_classes=100)
        with torch.no_grad():
            out = model(torch.randn(2, 3, 96, 96))
        assert out.shape == (2, 100)


def test_t11_baseline_rejects_hsm_mode():
    with pytest.raises(ValueError):
        build_model("resnet18", hsm_mode="none")


def test_t11_mobilenet_alias_delegates_to_build_baseline():
    """两个命名（我方 mobilenetv3_small / 队友 mobilenet_v3_small）指向同一构建器：
    同种子下逐位一致（新初始化权重随机，需各自重置种子再比较）。"""
    torch.manual_seed(0)
    a = build_model("mobilenetv3_small", num_classes=100)
    torch.manual_seed(0)
    b = build_model("mobilenet_v3_small", num_classes=100)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb), "别名两个名字应构建出相同结构的模型"
    with torch.no_grad():
        out_a = a(torch.randn(2, 3, 64, 64))
        out_b = b(torch.randn(2, 3, 64, 64))
    assert out_a.shape == out_b.shape == (2, 100)
