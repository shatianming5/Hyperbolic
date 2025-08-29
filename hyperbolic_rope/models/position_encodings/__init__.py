"""
H2-RoPE 位置编码模块

实现超曲位置编码的完整数学框架：
- H1DRoPE: 1D文本序列的双曲位置编码
- H2DRoPE: 2D视觉补丁的双曲位置编码  
- HybridRoPE: RoPE与H2-RoPE的混合门控
- 数值稳定性优化与Flash-Attention兼容

🆕 多模态位置空间统一化系统：
- UnifiedMinkowskiEmbedding: 统一1D/2D位置编码到4D Minkowski空间
- MinkowskiToEuclideanTransform: Flash-Attention兼容性变换
- AdaptivePositionalSpaceSelector: 自适应策略选择
- MathematicalVerificationProtocol: 数学正确性验证
- UnifiedMultimodalSystem: 完整的统一系统
"""

# 原有H2-RoPE组件
from .hyperbolic_rope_1d import H1DRoPE, H1DRoPEConfig
from .hyperbolic_rope_2d import H2DRoPE, H2DRoPEConfig
from .hybrid_rope import HybridRoPE, HybridRoPEConfig
from .rope_utils import RoPECache, MinkowskiProjection, NumericalStabilizer
from .classical_rope import ClassicalRoPE, ClassicalRoPE2D

# 🆕 多模态位置空间统一化系统组件
from .unified_minkowski_embedding import (
    UnifiedMinkowskiEmbedding, UnifiedMinkowskiConfig, MetricVerificationError,
    create_unified_minkowski_embedding
)
from .minkowski_flash_transform import (
    MinkowskiToEuclideanTransform, MinkowskiTransformConfig, 
    FlashAttentionMinkowskiWrapper, TransformationError,
    create_minkowski_flash_transform
)
from .adaptive_space_selector import (
    AdaptivePositionalSpaceSelector, AdaptiveSelectorConfig,
    SpaceStrategy, ComputeResource, PerformanceProfile,
    ComplexityEstimator, AccuracyEstimator,
    create_adaptive_space_selector
)
from .mathematical_verification import (
    MathematicalVerificationProtocol, VerificationConfig,
    VerificationLevel, VerificationStatus, VerificationResult,
    MetricPreservationVerifier, EquivalenceVerifier,
    NumericalStabilityVerifier, StatisticalSignificanceVerifier,
    create_verification_protocol
)
from .unified_multimodal_system import (
    UnifiedMultimodalSystem, UnifiedSystemConfig,
    MultimodalPositionProcessor, OperationMode,
    create_unified_multimodal_system
)

# 🆕 训练-推理一致性系统组件
from .consistent_kv_cache import (
    ConsistentKVCache, ConsistentCacheConfig,
    CacheSemantics, ConsistencyLevel, CacheValidationResult,
    PositionEncodingInterface, H2RoPEPositionEncoder,
    create_consistent_kv_cache
)
from .training_inference_consistency import (
    TrainingInferenceConsistencyProtocol, ConsistencyTestConfig,
    ConsistencyTestType, ConsistencyViolationType, TestResult,
    MockH2RoPEAttention, create_consistency_protocol
)

__all__ = [
    # === 原有H2-RoPE组件 ===
    
    # 1D双曲位置编码
    'H1DRoPE',
    'H1DRoPEConfig',
    
    # 2D双曲位置编码
    'H2DRoPE', 
    'H2DRoPEConfig',
    
    # 混合门控机制
    'HybridRoPE',
    'HybridRoPEConfig',
    
    # 工具类
    'RoPECache',
    'MinkowskiProjection',
    'NumericalStabilizer',
    
    # 经典RoPE基线
    'ClassicalRoPE',
    'ClassicalRoPE2D',
    
    # === 🆕 多模态位置空间统一化系统 ===
    
    # 统一Minkowski嵌入
    'UnifiedMinkowskiEmbedding',
    'UnifiedMinkowskiConfig', 
    'MetricVerificationError',
    'create_unified_minkowski_embedding',
    
    # Flash-Attention兼容变换
    'MinkowskiToEuclideanTransform',
    'MinkowskiTransformConfig',
    'FlashAttentionMinkowskiWrapper',
    'TransformationError',
    'create_minkowski_flash_transform',
    
    # 自适应策略选择
    'AdaptivePositionalSpaceSelector',
    'AdaptiveSelectorConfig',
    'SpaceStrategy',
    'ComputeResource', 
    'PerformanceProfile',
    'ComplexityEstimator',
    'AccuracyEstimator',
    'create_adaptive_space_selector',
    
    # 数学验证协议
    'MathematicalVerificationProtocol',
    'VerificationConfig',
    'VerificationLevel',
    'VerificationStatus',
    'VerificationResult',
    'MetricPreservationVerifier',
    'EquivalenceVerifier',
    'NumericalStabilityVerifier', 
    'StatisticalSignificanceVerifier',
    'create_verification_protocol',
    
    # 统一多模态系统（主接口）
    'UnifiedMultimodalSystem',
    'UnifiedSystemConfig',
    'MultimodalPositionProcessor',
    'OperationMode',
    'create_unified_multimodal_system',
    
    # === 🆕 训练-推理一致性系统 ===
    
    # 一致性KV缓存
    'ConsistentKVCache',
    'ConsistentCacheConfig',
    'CacheSemantics',
    'ConsistencyLevel',
    'CacheValidationResult',
    'PositionEncodingInterface',
    'H2RoPEPositionEncoder',
    'create_consistent_kv_cache',
    
    # 训练-推理一致性验证协议
    'TrainingInferenceConsistencyProtocol',
    'ConsistencyTestConfig',
    'ConsistencyTestType',
    'ConsistencyViolationType',
    'TestResult',
    'MockH2RoPEAttention',
    'create_consistency_protocol'
]