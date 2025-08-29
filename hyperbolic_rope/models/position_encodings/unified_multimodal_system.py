"""
统一多模态位置编码系统
集成所有核心组件，提供完整的多模态位置空间统一化解决方案

核心系统架构：
- UnifiedMinkowskiEmbedding: 1D/2D位置编码统一到4D Minkowski空间  
- MinkowskiToEuclideanTransform: Flash-Attention兼容性变换
- AdaptivePositionalSpaceSelector: 自适应策略选择
- MathematicalVerificationProtocol: 数学正确性验证

设计原则：
1. 数学严谨性：所有变换保持Minkowski度量的几何性质
2. 计算效率：根据资源约束自适应选择最优策略
3. 向后兼容：无缝集成到现有H2-RoPE架构中
4. 可验证性：提供完整的数学验证和测试框架
"""

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from typing import Optional, Tuple, Union, Dict, Any, List
import warnings
import logging
from dataclasses import dataclass
from enum import Enum

from .unified_minkowski_embedding import (
    UnifiedMinkowskiEmbedding, UnifiedMinkowskiConfig, create_unified_minkowski_embedding
)
from .minkowski_flash_transform import (
    MinkowskiToEuclideanTransform, MinkowskiTransformConfig, FlashAttentionMinkowskiWrapper,
    create_minkowski_flash_transform
)
from .adaptive_space_selector import (
    AdaptivePositionalSpaceSelector, AdaptiveSelectorConfig, ComputeResource, SpaceStrategy,
    create_adaptive_space_selector
)
from .mathematical_verification import (
    MathematicalVerificationProtocol, VerificationConfig, VerificationLevel,
    create_verification_protocol
)

logger = logging.getLogger(__name__)


class OperationMode(Enum):
    """操作模式"""
    PERFORMANCE = "performance"    # 性能优先
    ACCURACY = "accuracy"         # 精度优先  
    BALANCED = "balanced"         # 平衡模式
    RESEARCH = "research"         # 研究模式（最高验证级别）


@dataclass
class UnifiedSystemConfig:
    """统一系统配置"""
    
    # 基础模型参数
    d_model: int = 768
    num_heads: int = 12
    max_text_len: int = 2048
    max_vision_patches: int = 196
    
    # 操作模式
    operation_mode: OperationMode = OperationMode.BALANCED
    
    # 组件启用开关
    enable_unified_embedding: bool = True
    enable_flash_transform: bool = True  
    enable_adaptive_selection: bool = True
    enable_verification: bool = True
    
    # 性能调优
    accuracy_weight: float = 0.4        # 精度权重（vs 性能）
    memory_budget_mb: float = 8192      # 内存预算
    compute_budget_gflops: float = 100  # 计算预算
    latency_budget_ms: float = 100      # 延迟预算
    
    # 验证级别
    verification_level: VerificationLevel = VerificationLevel.STANDARD
    verification_tolerance: float = 1e-4
    
    # 缓存和优化
    enable_caching: bool = True
    cache_lifetime_seconds: float = 300.0
    
    # 调试选项
    debug_mode: bool = False
    profile_performance: bool = False
    log_decisions: bool = True


class MultimodalPositionProcessor:
    """多模态位置处理器 - 核心计算逻辑封装"""
    
    def __init__(self, config: UnifiedSystemConfig):
        self.config = config
        
        # 创建核心组件
        self.unified_embedding = None
        self.flash_transform = None
        self.adaptive_selector = None
        self.verification_protocol = None
        
        self._initialize_components()
        
        # 运行时状态
        self.current_strategy = None
        self.performance_stats = {
            'total_processes': 0,
            'strategy_usage': {},
            'verification_results': []
        }
    
    def _initialize_components(self):
        """初始化各个组件"""
        
        try:
            # 1. 统一Minkowski嵌入
            if self.config.enable_unified_embedding:
                embedding_config = UnifiedMinkowskiConfig(
                    target_dim=4,
                    d_model=self.config.d_model,
                    enable_verification=self.config.enable_verification,
                    debug_mode=self.config.debug_mode
                )
                self.unified_embedding = UnifiedMinkowskiEmbedding(embedding_config)
                logger.info("UnifiedMinkowskiEmbedding初始化完成")
            
            # 2. Flash-Attention变换
            if self.config.enable_flash_transform:
                transform_config = MinkowskiTransformConfig(
                    d_model=self.config.d_model,
                    num_heads=self.config.num_heads,
                    verify_equivalence=self.config.enable_verification,
                    debug_mode=self.config.debug_mode
                )
                self.flash_transform = MinkowskiToEuclideanTransform(transform_config)
                logger.info("MinkowskiToEuclideanTransform初始化完成")
            
            # 3. 自适应策略选择器
            if self.config.enable_adaptive_selection:
                selector_config = AdaptiveSelectorConfig(
                    d_model=self.config.d_model,
                    num_heads=self.config.num_heads,
                    accuracy_weight=self.config.accuracy_weight,
                    debug_mode=self.config.debug_mode,
                    log_strategy_decisions=self.config.log_decisions
                )
                self.adaptive_selector = AdaptivePositionalSpaceSelector(selector_config)
                logger.info("AdaptivePositionalSpaceSelector初始化完成")
            
            # 4. 数学验证协议
            if self.config.enable_verification:
                verification_config = VerificationConfig(
                    level=self.config.verification_level,
                    tolerance=self.config.verification_tolerance,
                    debug_mode=self.config.debug_mode
                )
                self.verification_protocol = MathematicalVerificationProtocol(verification_config)
                logger.info("MathematicalVerificationProtocol初始化完成")
        
        except Exception as e:
            logger.error(f"组件初始化失败: {e}")
            raise
    
    def process_multimodal_positions(self,
                                   text_pos_1d: Optional[Tensor] = None,
                                   vision_pos_2d: Optional[Tensor] = None,
                                   compute_resources: Optional[ComputeResource] = None) -> Tuple[Optional[Tensor], Optional[Tensor], Dict[str, Any]]:
        """
        处理多模态位置编码的主接口
        
        Args:
            text_pos_1d: 1D文本位置编码 (batch, text_len, 2)
            vision_pos_2d: 2D视觉位置编码 (batch, patch_num, 4)
            compute_resources: 计算资源约束
            
        Returns:
            (unified_text_pos, unified_vision_pos, processing_info)
        """
        
        self.performance_stats['total_processes'] += 1
        processing_info = {
            'strategy_used': None,
            'processing_time_ms': 0.0,
            'verification_passed': False,
            'warnings': []
        }
        
        start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        end_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        
        try:
            if start_time:
                start_time.record()
            
            # 1. 自适应策略选择
            strategy = self._select_processing_strategy(
                text_pos_1d, vision_pos_2d, compute_resources
            )
            processing_info['strategy_used'] = strategy.value if strategy else 'direct'
            
            # 2. 执行处理
            unified_text, unified_vision = self._execute_processing_strategy(
                strategy, text_pos_1d, vision_pos_2d
            )
            
            # 3. 验证结果（如果启用）
            if self.config.enable_verification and self.verification_protocol:
                verification_result = self._verify_processing_results(
                    text_pos_1d, vision_pos_2d, unified_text, unified_vision
                )
                processing_info['verification_passed'] = verification_result
                self.performance_stats['verification_results'].append(verification_result)
            else:
                processing_info['verification_passed'] = True
            
            # 4. 记录统计信息
            if strategy:
                if strategy.value not in self.performance_stats['strategy_usage']:
                    self.performance_stats['strategy_usage'][strategy.value] = 0
                self.performance_stats['strategy_usage'][strategy.value] += 1
            
            if end_time and start_time:
                end_time.record()
                torch.cuda.synchronize()
                processing_info['processing_time_ms'] = start_time.elapsed_time(end_time)
            
            return unified_text, unified_vision, processing_info
            
        except Exception as e:
            processing_info['warnings'].append(f"处理失败: {str(e)}")
            logger.error(f"多模态位置处理失败: {e}")
            
            # 返回降级结果
            if text_pos_1d is not None:
                fallback_text = F.pad(text_pos_1d, (0, 2), value=0.0)
            else:
                fallback_text = None
                
            return fallback_text, vision_pos_2d, processing_info
    
    def _select_processing_strategy(self,
                                  text_pos_1d: Optional[Tensor],
                                  vision_pos_2d: Optional[Tensor], 
                                  compute_resources: Optional[ComputeResource]) -> Optional[SpaceStrategy]:
        """选择处理策略"""
        
        if not self.config.enable_adaptive_selection or not self.adaptive_selector:
            return None
        
        # 推断序列长度
        text_len = text_pos_1d.shape[1] if text_pos_1d is not None else 0
        vision_patches = vision_pos_2d.shape[1] if vision_pos_2d is not None else 0
        
        # 使用默认资源配置
        if compute_resources is None:
            compute_resources = ComputeResource(
                memory_budget_mb=self.config.memory_budget_mb,
                compute_budget_gflops=self.config.compute_budget_gflops,
                latency_budget_ms=self.config.latency_budget_ms,
                batch_size=text_pos_1d.shape[0] if text_pos_1d is not None else 1,
                device_type="cuda" if torch.cuda.is_available() else "cpu"
            )
        
        # 根据操作模式调整质量要求
        quality_requirements = {
            OperationMode.PERFORMANCE: 0.90,
            OperationMode.BALANCED: 0.95,
            OperationMode.ACCURACY: 0.98,
            OperationMode.RESEARCH: 0.99
        }
        
        quality_requirement = quality_requirements.get(self.config.operation_mode, 0.95)
        
        return self.adaptive_selector.select_optimal_strategy(
            text_len, vision_patches, compute_resources, quality_requirement
        )
    
    def _execute_processing_strategy(self,
                                   strategy: Optional[SpaceStrategy],
                                   text_pos_1d: Optional[Tensor],
                                   vision_pos_2d: Optional[Tensor]) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        """执行选定的处理策略"""
        
        if strategy and self.adaptive_selector:
            # 使用自适应策略
            return self.adaptive_selector.apply_strategy(strategy, text_pos_1d, vision_pos_2d)
        
        elif self.unified_embedding:
            # 使用默认统一嵌入
            return self.unified_embedding(text_pos_1d, vision_pos_2d)
        
        else:
            # 最基本的处理：简单填充
            unified_text = F.pad(text_pos_1d, (0, 2), value=0.0) if text_pos_1d is not None else None
            unified_vision = vision_pos_2d  # 视觉位置已经是4D
            
            return unified_text, unified_vision
    
    def _verify_processing_results(self,
                                 original_text_1d: Optional[Tensor],
                                 original_vision_2d: Optional[Tensor],
                                 unified_text: Optional[Tensor], 
                                 unified_vision: Optional[Tensor]) -> bool:
        """验证处理结果的数学正确性"""
        
        try:
            test_data = {
                'original_1d': original_text_1d,
                'original_2d': original_vision_2d,
                'unified_text': unified_text,
                'unified_vision': unified_vision
            }
            
            # 运行快速验证（仅度量保持性）
            metric_result = self.verification_protocol.metric_verifier.verify_minkowski_metric_preservation(
                original_text_1d, original_vision_2d, unified_text, unified_vision
            )
            
            return metric_result.status.value in ['passed', 'warning']
            
        except Exception as e:
            logger.warning(f"验证过程失败: {e}")
            return False
    
    def get_flash_attention_wrapper(self) -> Optional[FlashAttentionMinkowskiWrapper]:
        """获取Flash-Attention包装器"""
        if self.flash_transform:
            return FlashAttentionMinkowskiWrapper(self.flash_transform)
        return None
    
    def run_comprehensive_verification(self,
                                     test_text_1d: Optional[Tensor] = None,
                                     test_vision_2d: Optional[Tensor] = None) -> Dict[str, Any]:
        """运行全面的数学验证"""
        
        if not self.verification_protocol:
            return {'error': '验证协议未启用'}
        
        # 处理测试数据
        unified_text, unified_vision, _ = self.process_multimodal_positions(
            test_text_1d, test_vision_2d
        )
        
        # 准备验证数据
        test_data = {
            'original_1d': test_text_1d,
            'original_2d': test_vision_2d,
            'unified_text': unified_text,
            'unified_vision': unified_vision
        }
        
        # 运行完整验证套件
        verification_results = self.verification_protocol.run_full_verification_suite(
            self.unified_embedding,
            self.flash_transform,
            test_data
        )
        
        # 生成报告
        report = self.verification_protocol.generate_verification_report(verification_results)
        
        return {
            'results': verification_results,
            'report': report,
            'summary': self.verification_protocol.get_verification_summary()
        }
    
    def get_performance_statistics(self) -> Dict[str, Any]:
        """获取性能统计信息"""
        
        stats = self.performance_stats.copy()
        
        # 添加组件统计
        if self.unified_embedding:
            stats['embedding_stats'] = self.unified_embedding.get_embedding_stats()
        
        if self.flash_transform:
            stats['transform_stats'] = self.flash_transform.get_transform_stats()
        
        if self.adaptive_selector:
            stats['selector_stats'] = self.adaptive_selector.get_selector_stats()
        
        # 计算成功率
        if self.performance_stats['verification_results']:
            success_rate = sum(self.performance_stats['verification_results']) / len(self.performance_stats['verification_results'])
            stats['verification_success_rate'] = success_rate
        
        return stats


class UnifiedMultimodalSystem(nn.Module):
    """
    统一多模态位置编码系统主类
    
    提供完整的多模态位置空间统一化解决方案，
    集成了所有核心数学组件和验证系统。
    """
    
    def __init__(self, config: UnifiedSystemConfig):
        super().__init__()
        self.config = config
        
        # 创建处理器
        self.processor = MultimodalPositionProcessor(config)
        
        # 注册为模块参数
        if self.processor.unified_embedding:
            self.unified_embedding = self.processor.unified_embedding
        
        if self.processor.flash_transform:
            self.flash_transform = self.processor.flash_transform
            
        if self.processor.adaptive_selector:
            self.adaptive_selector = self.processor.adaptive_selector
        
        logger.info(f"UnifiedMultimodalSystem初始化完成: mode={config.operation_mode.value}")
    
    def forward(self,
                text_pos_1d: Optional[Tensor] = None,
                vision_pos_2d: Optional[Tensor] = None,
                compute_resources: Optional[ComputeResource] = None) -> Tuple[Optional[Tensor], Optional[Tensor], Dict[str, Any]]:
        """
        前向传播
        
        Args:
            text_pos_1d: 1D文本位置编码
            vision_pos_2d: 2D视觉位置编码
            compute_resources: 计算资源约束
            
        Returns:
            (unified_text_pos, unified_vision_pos, processing_info)
        """
        return self.processor.process_multimodal_positions(
            text_pos_1d, vision_pos_2d, compute_resources
        )
    
    def get_flash_attention_scores(self,
                                 q: Tensor,
                                 k: Tensor,
                                 use_minkowski: bool = True) -> Tensor:
        """计算Flash-Attention兼容的注意力分数"""
        
        if self.processor.flash_transform and use_minkowski:
            return self.processor.flash_transform.compute_minkowski_attention_scores(q, k)
        else:
            # 标准点积注意力
            return torch.matmul(q, k.transpose(-2, -1))
    
    def verify_mathematical_correctness(self,
                                      test_size: int = 10) -> Dict[str, Any]:
        """验证数学正确性"""
        
        # 生成测试数据
        test_text_1d = torch.randn(2, test_size, 2) * 0.1
        test_vision_2d = torch.randn(2, test_size, 4) * 0.1
        
        return self.processor.run_comprehensive_verification(test_text_1d, test_vision_2d)
    
    def get_system_info(self) -> Dict[str, Any]:
        """获取系统信息"""
        
        return {
            'config': {
                'operation_mode': self.config.operation_mode.value,
                'd_model': self.config.d_model,
                'num_heads': self.config.num_heads,
                'verification_level': self.config.verification_level.value,
            },
            'components_enabled': {
                'unified_embedding': self.config.enable_unified_embedding,
                'flash_transform': self.config.enable_flash_transform,
                'adaptive_selection': self.config.enable_adaptive_selection,
                'verification': self.config.enable_verification,
            },
            'performance_stats': self.processor.get_performance_statistics()
        }


def create_unified_multimodal_system(d_model: int = 768,
                                    num_heads: int = 12,
                                    operation_mode: OperationMode = OperationMode.BALANCED,
                                    verification_level: VerificationLevel = VerificationLevel.STANDARD) -> UnifiedMultimodalSystem:
    """创建统一多模态系统的便捷函数"""
    
    config = UnifiedSystemConfig(
        d_model=d_model,
        num_heads=num_heads,
        operation_mode=operation_mode,
        verification_level=verification_level
    )
    
    return UnifiedMultimodalSystem(config)


# 导出接口
__all__ = [
    'UnifiedMultimodalSystem',
    'UnifiedSystemConfig',
    'MultimodalPositionProcessor',
    'OperationMode',
    'create_unified_multimodal_system'
]