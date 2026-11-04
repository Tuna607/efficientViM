"""MPS bmm 最小探针：逐步定位 MPS 崩溃的具体算子形态。

用法：python scripts/mps_probe.py
每一步成功打印 [OK]，崩溃则进程原生终止（最后打印的一步即崩溃点）。
"""
import torch
import sys

print(f"torch={torch.__version__}  macos 兼容性探针开始", flush=True)

print("step1: 2D matmul (4,8)@(8,4) ...", flush=True)
a = torch.randn(4, 8, device="mps"); b = torch.randn(8, 4, device="mps")
(a @ b).sum().item()
print("[OK] step1", flush=True)

print("step2: 3D contiguous bmm (2,8,16)@(2,16,4) ...", flush=True)
a = torch.randn(2, 8, 16, device="mps"); b = torch.randn(2, 16, 4, device="mps")
torch.bmm(a, b).sum().item()
print("[OK] step2", flush=True)

print("step3: 3D matmul @ 转置非连续操作数 (2,8,16)@(2,4,16).transpose(-2,-1) [HSMSSD 模式] ...", flush=True)
a = torch.randn(2, 8, 16, device="mps"); b = torch.randn(2, 4, 16, device="mps")
(a @ b.transpose(-2, -1)).sum().item()
print("[OK] step3", flush=True)

print("step4: 反向传播 through bmm ...", flush=True)
a = torch.randn(2, 8, 16, device="mps", requires_grad=True)
b = torch.randn(2, 16, 4, device="mps", requires_grad=True)
(a @ b).sum().backward()
print("[OK] step4", flush=True)

print("step5: adaptive_avg_pool1d (2,32,16)->1 ...", flush=True)
t = torch.randn(2, 32, 16, device="mps")
torch.nn.functional.adaptive_avg_pool1d(t, 1)
print("[OK] step5", flush=True)

print("step6:BatchNorm1d on (2,32,16) ...", flush=True)
bn = torch.nn.BatchNorm1d(32).to("mps")
bn(torch.randn(2, 32, 16, device="mps"))
print("[OK] step6", flush=True)

print("全部通过", flush=True)
sys.exit(0)
