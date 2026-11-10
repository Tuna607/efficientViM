"""pytest 全局夹具：路径注入 + 官方模型 import 垫片（不修改任何文件）。

1. 项目根目录加入 sys.path —— 使 `import src.models` 可用；
2. official/classification 加入 sys.path —— 使 `import models` 载入官方模型包
   （注意顺序：项目根在前，官方路径 append 在后，两者不冲突）；
3. timm.layers 运行时别名垫片 —— timm==0.5.4 无 `timm.layers` 顶层模块，
   官方代码 `from timm.layers import trunc_normal_ / SqueezeExcite` 需要它
   （方案复用 docs/environment.md 冒烟测试，未修改 official/ 任何文件）。
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

_OFFICIAL_CLASSIFICATION = _PROJECT_ROOT / "official" / "classification"
if str(_OFFICIAL_CLASSIFICATION) not in sys.path:
    sys.path.append(str(_OFFICIAL_CLASSIFICATION))

import timm.models.layers as _timm_model_layers  # noqa: E402

sys.modules.setdefault("timm.layers", _timm_model_layers)  # noqa: E402
