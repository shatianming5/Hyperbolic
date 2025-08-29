"""
自适应位置空间选择器
基于计算资源和精度需求动态选择最优的多模态位置编码策略

核心策略理论：
- 完整统一空间：最高精度，最高计算成本
- 分离融合策略：中等精度，中等成本
- 投影近似策略：低精度，低成本
- 渐进式策略：超长序列的时间空间权衡

数学复杂度分析：
1. 空间复杂度：O(seq_len * d_model) vs O(seq_len²)
2. 时间复杂度：Flash-Attention O(N) vs 标准注意力 O(N²)
3. 精度损失：量化分析不同策略的数学误差
"""

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from typing import Optional, Tuple, Union, Dict, Any, List, NamedTuple
import math
import time
import warnings
from dataclasses import dataclass
from enum import Enum
import logging

from .unified_minkowski_embedding import UnifiedMinkowskiEmbedding, UnifiedMinkowskiConfig
from .minkowski_flash_transform import MinkowskiToEuclideanTransform, MinkowskiTransformConfig

logger = logging.getLogger(__name__)


class SpaceStrategy(Enum):
    """位置空间策略"""
    UNIFIED_4D = "unified_4d"              # 完整4D统一空间
    SEPARATED_FUSION = "separated_fusion"   # 分离计算后融合
    PROJECTED_APPROX = "projected_approx"   # 降维投影近似
    PROGRESSIVE = "progressive"             # 渐进式处理
    ADAPTIVE_HYBRID = "adaptive_hybrid"     # 自适应混合


class ComputeResource(NamedTuple):
    """计算资源描述"""
    memory_budget_mb: float      # 内存预算 (MB)
    compute_budget_gflops: float # 计算预算 (GFLOPS)
    latency_budget_ms: float     # 延迟预算 (ms)
    batch_size: int              # 批大小
    device_type: str             # 设备类型 ("cuda", "cpu", "mps")


@dataclass
class PerformanceProfile:
    """性能剖面"""
    strategy: SpaceStrategy
    memory_usage_mb: float
    compute_cost_gflops: float
    latency_ms: float
    accuracy_score: float        # 数学精度分数 [0, 1]
    
    def efficiency_score(self, resources: ComputeResource, 
                        accuracy_weight: float = 0.4) -> float:
        """计算效率分数（越高越好）"""
        
        # 资源利用率（越接近预算越好，但不能超出）
        memory_util = min(self.memory_usage_mb / resources.memory_budget_mb, 1.0)
        compute_util = min(self.compute_cost_gflops / resources.compute_budget_gflops, 1.0)
        latency_util = min(self.latency_ms / resources.latency_budget_ms, 1.0)
        
        # 如果超出预算，严重惩罚
        if (self.memory_usage_mb > resources.memory_budget_mb or
            self.compute_cost_gflops > resources.compute_budget_gflops or
            self.latency_ms > resources.latency_budget_ms):
            return 0.0
        
        # 综合效率分数
        resource_score = (memory_util + compute_util + latency_util) / 3.0
        
        # 平衡资源利用率和精度
        efficiency = (1 - accuracy_weight) * resource_score + accuracy_weight * self.accuracy_score
        
        return efficiency


@dataclass
class AdaptiveSelectorConfig:
    """自适应选择器配置"""
    
    # 基础参数
    d_model: int = 768
    num_heads: int = 12
    
    # 策略评估参数
    accuracy_weight: float = 0.4          # 精度权重
    enable_profiling: bool = True         # 启用性能剖析
    profiling_warmup_steps: int = 5       # 剖析预热步数
    
    # 缓存与优化
    enable_strategy_caching: bool = True  # 启用策略缓存
    cache_lifetime_seconds: float = 300.0 # 缓存生存时间
    
    # 降级策略
    fallback_strategy: SpaceStrategy = SpaceStrategy.SEPARATED_FUSION
    enable_progressive_fallback: bool = True
    
    # 数值稳定性
    min_accuracy_threshold: float = 0.95  # 最小精度要求
    max_memory_overhead: float = 2.0      # 最大内存开销倍数
    
    # 调试选项
    debug_mode: bool = False
    log_strategy_decisions: bool = True


class ComplexityEstimator:
    """计算复杂度估算器"""
    
    @staticmethod
    def estimate_unified_4d_complexity(text_len: int, vision_patches: int, 
                                     d_model: int, num_heads: int) -> Dict[str, float]:
        """估算完整4D统一空间的复杂度"""
        
        head_dim = d_model // num_heads
        
        # 内存复杂度
        # 统一位置编码存储
        unified_text_memory = text_len * 4 * 4  # 4 bytes per float, 4D
        unified_vision_memory = vision_patches * 4 * 4
        
        # 跨模态注意力矩阵
        cross_attn_memory = text_len * vision_patches * 4
        
        total_memory_mb = (unified_text_memory + unified_vision_memory + cross_attn_memory) / (1024 * 1024)
        
        # 计算复杂度 (GFLOPS)
        # 位置编码变换
        pos_encoding_flops = (text_len + vision_patches) * head_dim * 4 * 2  # 矩阵乘法
        
        # 跨模态注意力计算
        cross_attn_flops = text_len * vision_patches * head_dim * 2  # QK^T 和 attention*V
        
        total_compute_gflops = (pos_encoding_flops + cross_attn_flops) / 1e9
        
        # 延迟估算 (ms) - 基于经验公式
        base_latency = 0.001  # 1ms基础延迟
        compute_latency = total_compute_gflops * 100  # 假设100ms/GFLOP
        memory_latency = total_memory_mb * 0.01  # 内存带宽影响
        
        total_latency_ms = base_latency + compute_latency + memory_latency
        
        return {
            'memory_mb': total_memory_mb,
            'compute_gflops': total_compute_gflops,
            'latency_ms': total_latency_ms
        }
    
    @staticmethod
    def estimate_separated_fusion_complexity(text_len: int, vision_patches: int,
                                           d_model: int, num_heads: int) -> Dict[str, float]:
        """估算分离融合策略的复杂度"""
        
        head_dim = d_model // num_heads
        
        # 分离处理，减少跨模态交互的直接成本
        text_self_attn = text_len * text_len * head_dim * 2
        vision_self_attn = vision_patches * vision_patches * head_dim * 2
        
        # 融合层的成本较低
        fusion_cost = (text_len + vision_patches) * d_model * 2
        
        total_compute_gflops = (text_self_attn + vision_self_attn + fusion_cost) / 1e9
        
        # 内存需求较低（没有大的跨模态矩阵）
        total_memory_mb = (text_len * head_dim + vision_patches * head_dim) * 4 / (1024 * 1024)
        
        # 延迟主要来自计算
        total_latency_ms = total_compute_gflops * 80  # 稍微更高效
        
        return {
            'memory_mb': total_memory_mb,
            'compute_gflops': total_compute_gflops,
            'latency_ms': total_latency_ms
        }
    
    @staticmethod
    def estimate_projected_approx_complexity(text_len: int, vision_patches: int,
                                           d_model: int, num_heads: int) -> Dict[str, float]:
        """估算投影近似策略的复杂度"""
        
        head_dim = d_model // num_heads
        reduced_dim = head_dim // 2  # 降维到一半
        
        # 投影成本
        projection_cost = (text_len + vision_patches) * head_dim * reduced_dim * 2
        
        # 在降维空间中的注意力
        reduced_attention_cost = text_len * vision_patches * reduced_dim * 2
        
        total_compute_gflops = (projection_cost + reduced_attention_cost) / 1e9
        
        # 内存需求更低
        total_memory_mb = (text_len + vision_patches) * reduced_dim * 4 / (1024 * 1024)
        
        # 延迟最低
        total_latency_ms = total_compute_gflops * 60
        
        return {
            'memory_mb': total_memory_mb,
            'compute_gflops': total_compute_gflops,
            'latency_ms': total_latency_ms
        }
    
    @staticmethod
    def estimate_progressive_complexity(text_len: int, vision_patches: int,
                                      d_model: int, num_heads: int,
                                      window_size: int = 512) -> Dict[str, float]:
        """估算渐进式处理的复杂度"""
        
        head_dim = d_model // num_heads
        num_windows = math.ceil(max(text_len, vision_patches) / window_size)
        
        # 窗口内处理
        window_cost_per_step = window_size * window_size * head_dim * 2
        total_window_cost = num_windows * window_cost_per_step
        
        # 窗口间连接的成本
        inter_window_cost = num_windows * window_size * head_dim
        
        total_compute_gflops = (total_window_cost + inter_window_cost) / 1e9
        
        # 内存需求是窗口大小的函数
        total_memory_mb = window_size * head_dim * 4 / (1024 * 1024)
        
        # 延迟取决于窗口数量
        total_latency_ms = num_windows * 10  # 每个窗口10ms
        
        return {
            'memory_mb': total_memory_mb,
            'compute_gflops': total_compute_gflops,
            'latency_ms': total_latency_ms
        }


class AccuracyEstimator:
    """精度估算器"""
    
    @staticmethod
    def estimate_strategy_accuracy(strategy: SpaceStrategy,
                                 text_len: int, vision_patches: int) -> float:
        """估算策略的数学精度分数"""
        
        if strategy == SpaceStrategy.UNIFIED_4D:
            # 完整统一空间：最高精度
            return 1.0
        
        elif strategy == SpaceStrategy.SEPARATED_FUSION:
            # 分离融合：稍有精度损失
            # 损失主要来自跨模态交互的简化
            interaction_loss = min(0.05, 100 / (text_len + vision_patches))
            return 1.0 - interaction_loss
        
        elif strategy == SpaceStrategy.PROJECTED_APPROX:
            # 投影近似：中等精度损失
            # 损失来自维度压缩
            compression_ratio = 0.5  # 压缩到一半
            compression_loss = 0.1 * (1 - compression_ratio)
            return 1.0 - compression_loss
        
        elif strategy == SpaceStrategy.PROGRESSIVE:
            # 渐进式：取决于窗口大小
            sequence_length = max(text_len, vision_patches)
            if sequence_length < 1000:
                return 0.98  # 短序列损失很小
            elif sequence_length < 10000:
                return 0.95  # 中等序列有一定损失
            else:
                return 0.90  # 长序列损失较大
        
        else:
            # 未知策略：保守估计
            return 0.85


class AdaptivePositionalSpaceSelector(nn.Module):
    """
    自适应位置空间选择器
    
    根据计算资源、序列长度和精度要求，动态选择最优的
    多模态位置编码处理策略。
    """
    
    def __init__(self, config: AdaptiveSelectorConfig):
        super().__init__()
        self.config = config
        
        # 创建各种策略的实现
        self._create_strategy_implementations()
        
        # 复杂度和精度估算器
        self.complexity_estimator = ComplexityEstimator()
        self.accuracy_estimator = AccuracyEstimator()
        
        # 缓存系统
        self.strategy_cache = {}
        self.performance_profiles = {}
        
        # 统计信息
        self.stats = {
            'selections_made': 0,
            'cache_hits': 0,
            'strategy_counts': {s: 0 for s in SpaceStrategy},
            'average_accuracy': 0.0
        }
        
        logger.info("AdaptivePositionalSpaceSelector初始化完成")
    
    def _create_strategy_implementations(self):
        """创建各种策略的具体实现"""
        
        # 统一4D空间实现
        unified_config = UnifiedMinkowskiConfig(
            target_dim=4,
            d_model=self.config.d_model
        )
        self.unified_embedding = UnifiedMinkowskiEmbedding(unified_config)
        
        # Flash-Attention变换实现
        transform_config = MinkowskiTransformConfig(
            d_model=self.config.d_model,
            num_heads=self.config.num_heads
        )
        self.flash_transform = MinkowskiToEuclideanTransform(transform_config)
        
        # 投影近似实现
        self.projection_layers = nn.ModuleDict({
            'text_proj': nn.Linear(4, 2),  # 4D → 2D
            'vision_proj': nn.Linear(4, 2),
            'restore_proj': nn.Linear(2, 4)  # 2D → 4D
        })
    
    def select_optimal_strategy(self,
                              text_len: int,
                              vision_patches: int,
                              resources: ComputeResource,
                              quality_requirement: float = 0.95) -> SpaceStrategy:
        """
        选择最优策略
        
        Args:
            text_len: 文本序列长度
            vision_patches: 视觉patch数量
            resources: 计算资源约束
            quality_requirement: 精度要求 [0, 1]
            
        Returns:
            选择的策略
        """
        
        self.stats['selections_made'] += 1
        
        # 检查缓存
        cache_key = self._generate_cache_key(text_len, vision_patches, resources, quality_requirement)
        
        if (self.config.enable_strategy_caching and 
            cache_key in self.strategy_cache and
            self._is_cache_valid(cache_key)):
            
            self.stats['cache_hits'] += 1
            return self.strategy_cache[cache_key]['strategy']
        
        # 评估所有可能的策略
        strategy_profiles = []
        
        for strategy in SpaceStrategy:
            try:
                profile = self._evaluate_strategy(
                    strategy, text_len, vision_patches, resources, quality_requirement
                )
                if profile is not None:
                    strategy_profiles.append(profile)
                    
            except Exception as e:
                logger.warning(f"策略 {strategy} 评估失败: {e}")
                continue
        
        # 选择最优策略
        if not strategy_profiles:
            logger.error("没有可用的策略")
            selected_strategy = self.config.fallback_strategy
        else:
            # 按效率分数排序
            strategy_profiles.sort(key=lambda p: p.efficiency_score(resources, self.config.accuracy_weight), reverse=True)
            selected_strategy = strategy_profiles[0].strategy
            
            # 更新性能剖面
            self.performance_profiles[selected_strategy] = strategy_profiles[0]
        
        # 更新统计
        self.stats['strategy_counts'][selected_strategy] += 1
        
        # 缓存结果
        if self.config.enable_strategy_caching:
            self.strategy_cache[cache_key] = {
                'strategy': selected_strategy,
                'timestamp': time.time(),
                'profiles': strategy_profiles
            }
        
        if self.config.log_strategy_decisions:
            logger.info(f"选择策略: {selected_strategy.value}, 文本长度: {text_len}, 视觉patch: {vision_patches}")
        
        return selected_strategy
    
    def _evaluate_strategy(self,
                          strategy: SpaceStrategy,
                          text_len: int,
                          vision_patches: int,
                          resources: ComputeResource,
                          quality_requirement: float) -> Optional[PerformanceProfile]:
        """评估单个策略的性能"""
        
        # 估算复杂度
        if strategy == SpaceStrategy.UNIFIED_4D:
            complexity = self.complexity_estimator.estimate_unified_4d_complexity(
                text_len, vision_patches, self.config.d_model, self.config.num_heads
            )
        elif strategy == SpaceStrategy.SEPARATED_FUSION:
            complexity = self.complexity_estimator.estimate_separated_fusion_complexity(
                text_len, vision_patches, self.config.d_model, self.config.num_heads
            )
        elif strategy == SpaceStrategy.PROJECTED_APPROX:
            complexity = self.complexity_estimator.estimate_projected_approx_complexity(
                text_len, vision_patches, self.config.d_model, self.config.num_heads
            )
        elif strategy == SpaceStrategy.PROGRESSIVE:
            complexity = self.complexity_estimator.estimate_progressive_complexity(
                text_len, vision_patches, self.config.d_model, self.config.num_heads
            )
        else:
            return None
        
        # 估算精度
        accuracy = self.accuracy_estimator.estimate_strategy_accuracy(
            strategy, text_len, vision_patches
        )
        
        # 检查精度是否满足要求
        if accuracy < quality_requirement:
            return None
        
        return PerformanceProfile(
            strategy=strategy,
            memory_usage_mb=complexity['memory_mb'],
            compute_cost_gflops=complexity['compute_gflops'],
            latency_ms=complexity['latency_ms'],
            accuracy_score=accuracy
        )
    
    def _generate_cache_key(self, text_len: int, vision_patches: int,
                          resources: ComputeResource, quality_requirement: float) -> str:
        """生成缓存键"""
        return f"tl{text_len}_vp{vision_patches}_mem{resources.memory_budget_mb}_comp{resources.compute_budget_gflops}_lat{resources.latency_budget_ms}_qual{quality_requirement}"
    
    def _is_cache_valid(self, cache_key: str) -> bool:
        """检查缓存是否有效"""
        if cache_key not in self.strategy_cache:
            return False
        
        cache_entry = self.strategy_cache[cache_key]
        age = time.time() - cache_entry['timestamp']
        
        return age < self.config.cache_lifetime_seconds
    
    def apply_strategy(self,
                      strategy: SpaceStrategy,
                      text_pos_1d: Optional[Tensor] = None,
                      vision_pos_2d: Optional[Tensor] = None) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        """应用选定的策略"""
        
        if strategy == SpaceStrategy.UNIFIED_4D:
            return self._apply_unified_4d_strategy(text_pos_1d, vision_pos_2d)
        
        elif strategy == SpaceStrategy.SEPARATED_FUSION:
            return self._apply_separated_fusion_strategy(text_pos_1d, vision_pos_2d)
        
        elif strategy == SpaceStrategy.PROJECTED_APPROX:
            return self._apply_projected_approx_strategy(text_pos_1d, vision_pos_2d)
        
        elif strategy == SpaceStrategy.PROGRESSIVE:
            return self._apply_progressive_strategy(text_pos_1d, vision_pos_2d)
        
        else:
            logger.error(f"未实现的策略: {strategy}")
            return text_pos_1d, vision_pos_2d
    
    def _apply_unified_4d_strategy(self,
                                 text_pos_1d: Optional[Tensor],
                                 vision_pos_2d: Optional[Tensor]) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        """应用完整4D统一策略"""
        return self.unified_embedding(text_pos_1d, vision_pos_2d)
    
    def _apply_separated_fusion_strategy(self,
                                       text_pos_1d: Optional[Tensor],
                                       vision_pos_2d: Optional[Tensor]) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        """应用分离融合策略"""
        # 分别处理，然后在更高层进行融合
        unified_text = None
        unified_vision = None
        
        if text_pos_1d is not None:
            # 1D保持为2D，简单扩展
            unified_text = F.pad(text_pos_1d, (0, 2), value=0.0)  # (batch, seq, 2) → (batch, seq, 4)
        
        if vision_pos_2d is not None:
            # 2D直接使用
            unified_vision = vision_pos_2d
        
        return unified_text, unified_vision
    
    def _apply_projected_approx_strategy(self,
                                       text_pos_1d: Optional[Tensor],
                                       vision_pos_2d: Optional[Tensor]) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        """应用投影近似策略"""
        
        unified_text = None
        unified_vision = None
        
        if text_pos_1d is not None:
            # 1D → 2D投影 → 4D恢复（有损压缩）
            text_2d = text_pos_1d  # 已经是2D
            unified_text = self.projection_layers['restore_proj'](text_2d)
        
        if vision_pos_2d is not None:
            # 4D → 2D投影 → 4D恢复（有损压缩）
            vision_2d = self.projection_layers['vision_proj'](vision_pos_2d)
            unified_vision = self.projection_layers['restore_proj'](vision_2d)
        
        return unified_text, unified_vision
    
    def _apply_progressive_strategy(self,
                                  text_pos_1d: Optional[Tensor],
                                  vision_pos_2d: Optional[Tensor]) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        """应用渐进式策略"""
        
        # 对于长序列，使用分块处理
        # 这里简化为直接应用分离融合策略
        return self._apply_separated_fusion_strategy(text_pos_1d, vision_pos_2d)
    
    def get_selector_stats(self) -> Dict[str, Any]:
        """获取选择器统计信息"""
        stats = self.stats.copy()
        
        # 添加缓存信息
        stats.update({
            'cache_size': len(self.strategy_cache),
            'performance_profiles_available': list(self.performance_profiles.keys()),
            'config': {
                'accuracy_weight': self.config.accuracy_weight,
                'fallback_strategy': self.config.fallback_strategy.value
            }
        })
        
        return stats
    
    def forward(self,
                text_pos_1d: Optional[Tensor] = None,
                vision_pos_2d: Optional[Tensor] = None,
                resources: Optional[ComputeResource] = None,
                quality_requirement: float = 0.95) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        """
        前向传播：自适应选择并应用策略
        
        Args:
            text_pos_1d: 1D文本位置编码
            vision_pos_2d: 2D视觉位置编码  
            resources: 计算资源约束
            quality_requirement: 精度要求
            
        Returns:
            (unified_text_pos, unified_vision_pos): 统一的位置编码
        """
        
        # 推断序列长度
        text_len = text_pos_1d.shape[1] if text_pos_1d is not None else 0
        vision_patches = vision_pos_2d.shape[1] if vision_pos_2d is not None else 0
        
        # 使用默认资源配置如果未提供
        if resources is None:
            resources = ComputeResource(
                memory_budget_mb=8192,  # 8GB
                compute_budget_gflops=100,
                latency_budget_ms=100,
                batch_size=1,
                device_type="cuda"
            )
        
        # 选择最优策略
        optimal_strategy = self.select_optimal_strategy(
            text_len, vision_patches, resources, quality_requirement
        )
        
        # 应用策略
        return self.apply_strategy(optimal_strategy, text_pos_1d, vision_pos_2d)


def create_adaptive_space_selector(d_model: int = 768,
                                 num_heads: int = 12,
                                 accuracy_weight: float = 0.4) -> AdaptivePositionalSpaceSelector:
    """创建自适应空间选择器的便捷函数"""
    
    config = AdaptiveSelectorConfig(
        d_model=d_model,
        num_heads=num_heads,
        accuracy_weight=accuracy_weight
    )
    
    return AdaptivePositionalSpaceSelector(config)


# 导出接口
__all__ = [
    'AdaptivePositionalSpaceSelector',
    'AdaptiveSelectorConfig',
    'SpaceStrategy',
    'ComputeResource',
    'PerformanceProfile',
    'ComplexityEstimator',
    'AccuracyEstimator',
    'create_adaptive_space_selector'
]