"""
Transformer架构模块

基于H2-RoPE的完整Transformer实现：
- H2TransformerForLM: 语言建模的Transformer
- H2ViTForClassification: 视觉分类的ViT
- H2MultimodalTransformer: 多模态Transformer
- 支持消融研究和对比实验的各种变体
"""

from .text_transformer import H2TransformerForLM, H2TransformerConfig
from .vision_transformer import H2ViTForClassification, H2ViTConfig
from .multimodal_transformer import H2MultimodalTransformer, H2MultimodalConfig
from .attention_layers import H2MultiHeadAttention, H2AttentionConfig
from .model_factory import create_h2_model, ModelType

__all__ = [
    # 文本模型
    'H2TransformerForLM',
    'H2TransformerConfig',
    
    # 视觉模型
    'H2ViTForClassification', 
    'H2ViTConfig',
    
    # 多模态模型
    'H2MultimodalTransformer',
    'H2MultimodalConfig',
    
    # 注意力层
    'H2MultiHeadAttention',
    'H2AttentionConfig',
    
    # 工厂函数
    'create_h2_model',
    'ModelType'
]