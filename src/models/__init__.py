"""src.models 包。

注意（给队友）：
- 本 __init__.py 仅作包声明；EfficientViM 适配实现由 feature/efficientvim-model
  分支的队友完成，合并时若两边都改过本文件，请手动合并后统一导出。
- 统一构建入口建议：最终在 build_model() 中同时分发 baselines 与
  EfficientViM 变体（见 src/models/baselines.py 顶部的接口说明）。
"""
