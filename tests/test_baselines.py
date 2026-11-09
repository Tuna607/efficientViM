# -*- coding: utf-8 -*-
"""基线模型模块测试（构建与前向形状，不训练）。"""
import pytest
import torch

from src.models.baselines import (
    BASELINE_MODELS,
    build_baseline,
    build_mobilenet_v3_small,
    build_resnet18,
    count_parameters,
)


@pytest.mark.parametrize("img_size", [32, 64])
@pytest.mark.parametrize("name", ["resnet18", "mobilenet_v3_small"])
def test_baseline_forward_shape(name, img_size):
    """统一接口：输入 [B,3,H,W] → 输出 [B,100]（任意方形分辨率）。"""
    model = build_baseline(name, num_classes=100)
    x = torch.randn(2, 3, img_size, img_size)
    with torch.inference_mode():
        out = model(x)
    assert tuple(out.shape) == (2, 100)
    assert torch.isfinite(out).all()


def test_build_baseline_dispatch_equals_direct_builders():
    m1 = build_baseline("resnet18", num_classes=100)
    m2 = build_resnet18(num_classes=100)
    assert type(m1) is type(m2)
    m3 = build_baseline("mobilenet_v3_small", num_classes=100)
    m4 = build_mobilenet_v3_small(num_classes=100)
    assert type(m3) is type(m4)
    assert set(BASELINE_MODELS) == {"resnet18", "mobilenet_v3_small"}


def test_build_baseline_unknown_name():
    with pytest.raises(ValueError):
        build_baseline("efficientnet_b0")


def test_resnet18_fc_replaced():
    model = build_resnet18(num_classes=100)
    assert model.fc.out_features == 100
    # 前向可反向（训练可用性冒烟）
    x, y = torch.randn(2, 3, 32, 32), torch.randint(0, 100, (2,))
    loss = torch.nn.functional.cross_entropy(model(x), y)
    loss.backward()
    assert model.fc.weight.grad is not None


def test_mobilenet_v3_small_classifier_replaced():
    model = build_mobilenet_v3_small(num_classes=100)
    assert model.classifier[-1].out_features == 100
    x = torch.randn(2, 3, 32, 32)
    assert tuple(model(x).shape) == (2, 100)


def test_parameter_counts_in_expected_ranges():
    # 100 类的官方结构参数量（无需精确到个位，范围校验防"忘换分类头"类错误）
    p_r18 = count_parameters(build_resnet18(num_classes=100))
    assert 10.0e6 < p_r18 < 12.0e6, f"resnet18 参数量异常: {p_r18}"
    p_mbnv3 = count_parameters(build_mobilenet_v3_small(num_classes=100))
    assert 1.0e6 < p_mbnv3 < 2.5e6, f"mobilenet_v3_small 参数量异常: {p_mbnv3}"


def test_eval_mode_and_device_move():
    model = build_baseline("resnet18", num_classes=100).eval()
    x = torch.randn(1, 3, 32, 32)
    with torch.inference_mode():
        assert tuple(model(x).shape) == (1, 100)
    model = model.to("cpu")  # 设备迁移可用（无 CUDA/MPS 时回退 cpu 语义检查）
    assert next(model.parameters()).device.type == "cpu"
