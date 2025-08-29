"""
Hyperbolic RoPE (H2-RoPE) 研究项目

超曲位置编码完整研究框架，包括：
- 1D/2D 双曲位置编码实现
- 文本、视觉、多模态数据处理
- 训练和推理框架
- 实验分析和可视化工具

版本: 0.1.0
"""

__version__ = "0.1.0"
__author__ = "H2-RoPE Research Team"

# 导入主要模块
from . import data
from . import models

__all__ = [
    'data',
    'models'
]