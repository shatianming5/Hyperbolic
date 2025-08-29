"""
Hyperbolic RoPE (H2-RoPE) 模型架构模块

完整的H2-RoPE模型实现，包括：
- 位置编码：1D/2D H2-RoPE、混合RoPE、经典RoPE
- Transformer架构：文本、视觉、多模态
- 注意力层：Flash-Attention兼容的H2多头注意力
- 工具类：KV-Cache、Minkowski投影、数值稳定器
- 模型工厂：自动化模型创建和消融研究
"""

# 位置编码模块
from .position_encodings import (
    H1DRoPE, H1DRoPEConfig,
    H2DRoPE, H2DRoPEConfig,
    HybridRoPE, HybridRoPEConfig,
    ClassicalRoPE, ClassicalRoPE2D,
    RoPECache, MinkowskiProjection, NumericalStabilizer
)

# Transformer架构模块
from .transformers import (
    H2TransformerForLM, H2TransformerConfig,
    H2ViTForClassification, H2ViTConfig,
    H2MultimodalTransformer, H2MultimodalConfig,
    H2MultiHeadAttention, H2AttentionConfig,
    create_h2_model, ModelType
)

# 模型工厂
from .transformers.model_factory import (
    H2ModelFactory, 
    ModelScale,
    create_ablation_suite
)

# 消融研究变体
from .ablation_variants import (
    AblationVariantType,
    AblationExperimentSuite,
    MinkowskiOnlyRoPE,
    KernelOnlyRoPE,
    FrequencySpectrumAnalyzer,
    CompressionStrategyTester,
    LongContextExtrapolationTester,
    HybridWeightAnalyzer
)

# 配置集成
from .config_integration import (
    ConfigConverter,
    AutoModelSelector,
    BackwardCompatibilityLayer,
    ConfigValidation
)

__version__ = "0.1.0"
__author__ = "H2-RoPE Research Team"

__all__ = [
    # 位置编码类
    'H1DRoPE', 'H1DRoPEConfig',
    'H2DRoPE', 'H2DRoPEConfig', 
    'HybridRoPE', 'HybridRoPEConfig',
    'ClassicalRoPE', 'ClassicalRoPE2D',
    
    # 工具类
    'RoPECache', 'MinkowskiProjection', 'NumericalStabilizer',
    
    # Transformer模型
    'H2TransformerForLM', 'H2TransformerConfig',
    'H2ViTForClassification', 'H2ViTConfig', 
    'H2MultimodalTransformer', 'H2MultimodalConfig',
    
    # 注意力层
    'H2MultiHeadAttention', 'H2AttentionConfig',
    
    # 模型工厂和工具
    'H2ModelFactory',
    'ModelType', 'ModelScale',
    'create_h2_model', 'create_ablation_suite',
    
    # 消融研究
    'AblationVariantType', 'AblationExperimentSuite',
    'MinkowskiOnlyRoPE', 'KernelOnlyRoPE',
    'FrequencySpectrumAnalyzer', 'CompressionStrategyTester',
    'LongContextExtrapolationTester', 'HybridWeightAnalyzer',
    
    # 配置集成
    'ConfigConverter', 'AutoModelSelector',
    'BackwardCompatibilityLayer', 'ConfigValidation',
]