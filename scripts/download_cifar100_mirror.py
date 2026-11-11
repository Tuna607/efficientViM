# -*- coding: utf-8 -*-
"""CIFAR-100 镜像下载脚本（可选工具：国内网络直连 cs.toronto.edu 过慢时使用）。

做法：把官方 tarball 的镜像副本下载到 <repo>/data/cifar-100-python.tar.gz 并校验
md5；torchvision.datasets.CIFAR100 发现文件已存在且 md5 正确时会直接解压，
不再走官方慢速源。md5 与 torchvision 内置校验值一致（eb9058c3...）。

用法（项目根目录）：
    python scripts/download_cifar100_mirror.py [目标路径]
退出码：0 成功；1 下载失败；2 md5 校验失败（请删除文件重试或改回官方源）。
"""
import hashlib
import sys
import time
import urllib.request
from pathlib import Path

# 官方 tarball 的 GitHub 镜像副本（内容与 cs.toronto.edu 官方文件逐字节一致）
MIRROR_URL = "https://github.com/xbash/cifar-dataset-mirror/raw/main/cifar-100-python.tar.gz"
EXPECTED_MD5 = "eb9058c3a382ffc7106e4002c42a8d85"
_UA = {"User-Agent": "Mozilla/5.0"}


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        total = int(r.headers.get("Content-Length") or 0)
        done, t0 = 0, time.time()
        with open(dest, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if done % (10 << 20) < (1 << 20):
                    spd = done / max(time.time() - t0, 1e-9) / 1024
                    pct = done / total * 100 if total else 0
                    print(f"  {done >> 20}MB / {total >> 20}MB ({pct:.0f}%) {spd:.0f}KB/s",
                          flush=True)
    return done


def main() -> int:
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        Path(__file__).resolve().parent.parent / "data" / "cifar-100-python.tar.gz"
    )
    print(f"目标: {dest}")
    if dest.exists() and _md5(dest) == EXPECTED_MD5:
        print("文件已存在且 md5 正确，无需下载")
        return 0

    for attempt in range(1, 4):
        try:
            size = _download(MIRROR_URL, dest)
            print(f"下载完成 {size / 1e6:.1f}MB")
            break
        except Exception as e:
            print(f"第 {attempt} 次尝试失败: {type(e).__name__}: {e}", flush=True)
            time.sleep(5)
    else:
        return 1

    got = _md5(dest)
    print(f"md5: 期望 {EXPECTED_MD5} / 实际 {got}")
    return 0 if got == EXPECTED_MD5 else 2


if __name__ == "__main__":
    sys.exit(main())
