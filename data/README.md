# data/ — 数据目录（不入库）

本目录被 `.gitignore` 排除，仅本文件作为获取说明入库。CIFAR-100（约 170 MB）
不随仓库分发，克隆后按 `README.md`「数据获取」一节准备：

```bash
# 方式 A：GitHub 镜像副本（国内网络推荐），自动校验 md5
python scripts/download_cifar100_mirror.py

# 方式 B：torchvision 官方源（首次运行训练脚本时自动触发）
python scripts/train_experiment.py configs/efficientvim_m1.yaml --seed 42
```

下载完成后本目录应有：

```
data/
└── cifar-100-python.tar.gz   # md5 与官方一致；torchvision 自动解压为 cifar-100-python/
```

验证集划分索引不在本目录，已入库锁定于 `experiments/splits/cifar100_split_seed42_val10.json`。
