# 数据模块 + 评测指标 + 基线模型：接口设计与测试结果（v1）

> 负责人：模块 B（基线复现与实验分析）
> 范围：`src/data/`、`src/evaluation/`、`src/models/baselines.py`、`configs/`、
> `experiments/templates/`、`tests/`、`scripts/verify_data_pipeline.py`
> 状态：模块开发完成、单元测试 35/35 通过；**未启动任何正式训练**（待全组统一训练框架）。
> 文档日期：2026-11-09

---

## 1. 统一接口约定（全组确认前的 v1 提案）

| # | 约定 | 实现位置 |
|---|---|---|
| 1 | 三种模型统一输入 `[B, 3, H, W]`、输出 `[B, 100]`（logits） | `src/models/baselines.py`（基线）、队友 EfficientViM 模块 |
| 2 | 模型通过统一构建接口创建：`build_baseline(name, num_classes=100)`；最终 `build_model()` 待整合 | `src/models/baselines.py` |
| 3 | CIFAR-100 划分：官方训练/测试集 + 训练集**分层**划 10% 验证（seed=42），索引保存 JSON 并可复用 | `src/data/cifar100.py`、`experiments/splits/` |
| 4 | 输入分辨率：模块默认 32（原生），`img_size` 参数支持任意方形输入；**最终取值未拍板**（见 §5 分析素材） | `src/data/cifar100.py` |
| 5 | 三种 DataLoader 职责明确：train（shuffle+drop_last）/ val / test（不打乱、不丢尾） | `CIFAR100DataModule` |
| 6 | 评测模块接受统一格式模型输出（logits `[B,C]` + targets `[B]`），提供纯函数/累积器/`evaluate_model` 三种用法 | `src/evaluation/metrics.py` |

---

## 2. 数据模块 `src/data/cifar100.py`

### 2.1 公开接口

```python
from src.data import CIFAR100DataModule, make_stratified_split, get_or_create_split

dm = CIFAR100DataModule(
    data_root="./data",            # 数据集下载位置（已在 .gitignore）
    split_dir="./experiments/splits",  # 划分索引位置（入库，锁定划分）
    seed=42, val_ratio=0.10,
    img_size=32,                   # ⚠️ 全组未拍板，仅作模块默认值
    batch_size=128, num_workers=0,
    train_aug=("random_crop", "horizontal_flip"),  # v1 默认增强
)
dm.prepare()                       # 下载(如需) + 生成/复用划分索引
train_loader = dm.train_loader()   # [B,3,32,32] float32, y∈[0,99] int64
val_loader   = dm.val_loader()
test_loader  = dm.test_loader()
dm.summary()                       # 实验记录用摘要 dict
dm.train_indices / dm.val_indices / dm.test_indices / dm.class_names
```

### 2.2 划分方案（已按指导书实施，未私自改动）

- 官方训练集 50,000 → **每类 500 张，分层随机取 10%（每类恰好 50）作验证**，
  得 train 45,000 / val 5,000；官方测试集 10,000 全部保留，只用于最终评估。
- 分层 + 固定种子（`numpy.random.default_rng(42)`），任何机器重跑结果一致。
- 划分索引落盘 `experiments/splits/cifar100_split_seed42_val10.json`（约 360KB，已入库），
  首次生成后自动复用；`force_recreate=True` 可重建（同种子结果不变）。
- 防泄漏：验证/测试集信息完全不参与划分；增强只在训练集应用。

### 2.3 预处理与增强（v1，正式方案待全组确认）

| 集合 | 管线 |
|---|---|
| train | Resize(仅 img_size≠32) → RandomCrop(4) → RandomHorizontalFlip → ToTensor → Normalize |
| val / test | Resize(仅 img_size≠32) → ToTensor → Normalize（无随机增强） |
| 归一化 | CIFAR-100 官方训练集统计 mean=(0.5071,0.4867,0.4408), std=(0.2675,0.2565,0.2761) |

`train_aug` 可关闭单项增强（消融/调试）；mixup/cutmix 等留待统一训练框架阶段加开关。

---

## 3. 评测模块 `src/evaluation/metrics.py`

```python
from src.evaluation import accuracy, per_class_accuracy, confusion_matrix, \
    error_cases, MetricAccumulator, evaluate_model

# ① 纯函数（单批）
accuracy(logits, targets, topk=(1, 5))            # [top1, top5]
per_class_accuracy(logits, targets, num_classes)  # np[C]（未出现类别为 NaN）
confusion_matrix(logits, targets, num_classes, normalize=None|"true"|"pred")
error_cases(logits, targets, top_k=None)          # 按置信度降序的错误样本列表

# ② 累积器（验证/测试循环，内存与样本数无关）
acc = MetricAccumulator(num_classes=100)
for images, targets in loader:
    acc.update(model(images), targets)
result = acc.compute()   # num_samples/top1/top5/per_class_accuracy/macro_accuracy/confusion_matrix

# ③ 完整评估入口（统一模型输出格式）
result = evaluate_model(model, val_loader, device="auto", num_classes=100,
                        top_k_errors=50, keep_predictions=True)
# result: 指标 + error_cases（跨批全局样本序号）+ predictions(probs[N,C], targets[N])
```

要点：
- `error_cases` 每项 `{index, true, pred, prob, true_prob}`，按 `prob` 降序 —— 为后续
  错误案例分析（最差类别、典型错误样本可视化）预留的接口。
- 模型输出若为元组（如 EfficientViM 蒸馏模式 `(z, z_dist)`），约定取第一项。
- `evaluate_model` 结果全部是 numpy/内建类型，可直接 JSON 落盘（原始结果可追溯）。

---

## 4. 基线模型 `src/models/baselines.py`

```python
from src.models.baselines import build_baseline, count_parameters

model = build_baseline("resnet18", num_classes=100)            # torchvision 官方结构
model = build_baseline("mobilenet_v3_small", num_classes=100)  # 同上
params = count_parameters(model)
```

- 只替换最后的分类头（fc / classifier 末层）为 100 类，**不改官方 stem**；
  ResNet-18 保留 7×7/stride=2，MobileNetV3-Small 全结构原样 —— 全组一致、可复现。
- 全卷积 + 自适应池化 ⇒ 任意方形输入（32/64/…）均可前向，分辨率由数据模块配置决定。
- `pretrained=False` 为课程复现默认；预训练仅做对比实验时开启（需记录权重来源）。
- `src/models/__init__.py` 仅作包声明并注明合并注意事项，**未与
  feature/efficientvim-model 分支抢文件**；统一 `build_model()` 入口待整合时在
  该处同时分发 baselines 与 EfficientViM 变体。

---

## 5. 输入分辨率讨论素材（队友问题 4 的调研结论）

官方 EfficientViM M1（`official/classification/models/EfficientViM.py`）：

- `state_dim=[49,25,9]` 只决定 HSM-SSD 的 `BCdt` **通道数**（`torch.split` 按
  state_dim 切通道），与空间序列长度无关；
- 序列长度 `L` 来自 `x.flatten(2)`，要求 `int(sqrt(L))² == L`（方形特征图）即可；
- Stem + 3 次 PatchMerging 共 4 次 ×2 下采样：输入 32×32 → 8×8(64)→4×4(16)→2×2(4)，
  **全部是平方数**；输入 64×64 → 16²/8²/4² 同样成立。

⇒ **32×32（原生）与 64×64 在结构上都可行**，不阻塞开发；最终拍板后只改配置的
`data.img_size`（ResNet/MobileNetV3 不受影响，EfficientViM 按上述约束取值即可）。
补充：官方 `flops()` 默认 shape=(3,224,224) 只用于统计，不影响前向。

---

## 6. 测试结果

运行环境（本机开发环境，与队友 Mac MPS 环境并行的第二环境）：
Python 3.10.22 · torch 2.14.1+cpu · torchvision 0.29.2+cpu · numpy 2.x · pytest 9.2.0

```
$ python -m pytest -q
35 passed in ~10s
```

| 测试文件 | 覆盖点 |
|---|---|
| `tests/test_data.py`（12 项） | 分层划分数量/互斥/每类 50/种子确定性；索引保存-加载-复用-重建；参数不匹配报错；三种 DataLoader 形状 `[B,3,32,32]`/标签范围 [0,99]/shuffle 与 drop_last 语义；img_size=64 支持；summary 字段 |
| `tests/test_metrics.py`（14 项） | 手工构造样本核对 top1/top5、逐类准确率（含 NaN 语义）、混淆矩阵（含归一化）、错误案例内容与置信度排序；跨批累积=单批一致；输入校验；`evaluate_model`（含元组输出、全局序号、top_k 截断、predictions 输出） |
| `tests/test_baselines.py`（9 项） | 两种基线 32/64 输入→`[2,100]` 输出；统一构建接口分发；未知模型报错；分类头替换；参数量范围（resnet18 ≈ 11.2M / mbnv3-small ≈ 1.5M）；反向传播可用 |

单元测试不下载真实数据（用同规模假数据集，50000/10000 校验仍然有效）；
真实数据端到端验证见 `scripts/verify_data_pipeline.py`（下载 160MB 后检查
划分、每类验证数=50、三种 loader 首批形状）。

### 6.1 真实数据验证记录（2026-11-09，本机 Windows CPU 环境）

`python scripts/verify_data_pipeline.py`（真实 CIFAR-100，md5 校验通过）全部通过：

```
[2] 划分摘要: n_train=45000 / n_val=5000 / n_test=10000, split_seed=42, val_ratio=0.1
[3] 分层验证集: 每类 50 样本，共 5000；训练/验证索引无交集: True
[4] train: x=(128,3,32,32) float32 y∈[0,99]   shuffle=Random   -> OK
    val  : x=(128,3,32,32) float32 y∈[0,98]   shuffle=Sequential -> OK
    test : x=(128,3,32,32) float32 y∈[0,97]   shuffle=Sequential -> OK
[5] 类别数: 100，类别名: ['apple','aquarium_fish','baby','bear','beaver'] ...
```

三模块整合冒烟（真实数据 + 基线模型 + evaluate_model，不训练）：

| 模型 | 参数量 | train batch(64) 前向+反向 | 备注 |
|---|---|---|---|
| resnet18 | 11.23M | OK（loss=4.99，随机初始化≈ln100） | |
| mobilenet_v3_small | 1.62M | OK（loss=4.61） | |

`evaluate_model`（随机初始化 ResNet-18，验证集前 512 样本）：top1=0.0039（≈1% 随机水平，
方向正确）、macro=0.0101、confusion_matrix=(100,100)、error_cases 按置信度排序返回、
keep_predictions 输出 probs=(512,100) —— 接口衔接正常。

> 国内网络直连官方源过慢时，可用 `scripts/download_cifar100_mirror.py` 先取镜像
> tarball（md5 校验后 torchvision 自动复用，不再走官方下载）。

---

## 7. 修改文件清单

```
configs/experiment_template.yaml            新增：三种模型统一实验配置模板
configs/baseline_resnet18.yaml              新增：ResNet-18 基线配置实例
configs/baseline_mobilenetv3_small.yaml     新增：MobileNetV3-Small 基线配置实例
experiments/README.md                       新增：experiments/ 目录约定
experiments/templates/experiment_record.md  新增：实验记录模板（指导书 §9.3 字段）
experiments/templates/results_seeds_template.csv  新增：三种子结果汇总 CSV 模板
experiments/splits/cifar100_split_seed42_val10.json  新增：官方数据生成的划分索引（锁定划分）
pytest.ini                                  新增：pytest 配置（禁缓存、testpaths）
scripts/verify_data_pipeline.py             新增：真实数据管道端到端验证脚本
scripts/download_cifar100_mirror.py         新增：CIFAR-100 国内镜像下载工具（可选）
src/__init__.py                             新增：包声明
src/data/__init__.py                        新增：数据模块导出
src/data/cifar100.py                        新增：数据模块主体（划分/变换/三种 DataLoader）
src/evaluation/__init__.py                  新增：评测模块导出
src/evaluation/metrics.py                   新增：指标纯函数/累积器/evaluate_model
src/models/__init__.py                      新增：包声明（含与队友分支合并提示）
src/models/baselines.py                     新增：两个基线的统一构建接口
tests/conftest.py                           新增：sys.path 配置
tests/test_data.py                          新增：数据模块测试
tests/test_metrics.py                       新增：指标模块测试
tests/test_baselines.py                     新增：基线模型测试
docs/data-metrics-baseline.md               新增：本文档
```

未修改：`official/`（全部原样）、`README.md`、`requirements.txt`、队友已有文件。

---

## 8. 与队友分支整合注意事项

1. `src/models/__init__.py` 双方都会动：合并时把 EfficientViM 构建函数与
   `build_baseline` 一起放进统一入口即可（两行改动，无结构冲突）。
2. 数据划分、增强、分辨率是**共享协议**：正式实验前按 §1 逐条确认；
   任何人在拍板前修改 `data.img_size / val_ratio / split_seed` 都会破坏公平对比。
3. 训练框架接入点建议：`engine` 里用 `dm.train_loader()/val_loader()`，
   评测用 `evaluate_model`；`dm.summary()` 直接写进实验记录。
4. 本机（Windows CPU）与 Mac MPS 环境的 torch 大版本不同（2.14 vs 2.8）：
   数据/评测模块只用了跨版本稳定的 API（经典 transforms、Subset、topk 等），
   并额外实现了 torch≥2.14 要求的 `__getitems__`（2.8 上无害），两边都能跑。

## 9. 待全组确认事项（拍板前不跑正式训练）

- [ ] 输入分辨率：32 原生 还是 64（§5 已给出结构可行性分析）
- [ ] 优化器/学习率/训练轮数（100–150）/warmup 的统一调参预算
- [ ] 增强是否加 Mixup/CutMix（指导书列为推荐拓展，需一致开关）
- [ ] 训练设备记录方式：Mac MPS 本机 vs 有 NVIDIA GPU 的机器（影响效率统计口径）
