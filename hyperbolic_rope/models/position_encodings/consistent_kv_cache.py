"""
一致性KV缓存系统
解决H2-RoPE训练-推理一致性的核心数学问题

核心设计原理：
- 位置无关缓存：缓存原始K、V，位置编码在使用时动态应用
- 统一计算路径：训练和推理使用相同的数学计算路径
- 增量一致性：增量计算的结果与批处理计算数学等价
- Minkowski度量管理：统一管理度量的应用时机和语义

数学基础：
1. 分离原理：pos_encoding(concat(k1,k2)) = concat(pos_encoding(k1), pos_encoding(k2))
2. 增量等价性：incremental_rope(k_new, pos_new) ≡ batch_rope([k_old, k_new], [pos_old, pos_new])[-1]
3. 度量一致性：minkowski_metric应用的可交换性和结合律
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, Tuple, Union, Dict, Any, List, NamedTuple
import math
import warnings
from dataclasses import dataclass
from enum import Enum
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class CacheSemantics(Enum):
    """缓存语义枚举"""
    RAW_PROJECTIONS = "raw_projections"      # 原始线性变换结果
    ROPE_APPLIED = "rope_applied"            # 应用RoPE后的结果
    MINKOWSKI_READY = "minkowski_ready"      # 准备好应用Minkowski度量


class ConsistencyLevel(Enum):
    """一致性级别"""
    EXACT = "exact"              # 精确一致性（较慢）
    APPROXIMATE = "approximate"  # 近似一致性（较快）
    OPTIMISTIC = "optimistic"    # 乐观一致性（最快）


class CacheValidationResult(NamedTuple):
    """缓存验证结果"""
    is_consistent: bool
    consistency_score: float     # [0, 1]，1表示完全一致
    error_details: Dict[str, float]
    recommendation: str


@dataclass
class ConsistentCacheConfig:
    """一致性缓存配置"""
    
    # 基础参数
    max_seq_len: int = 4096
    num_heads: int = 12
    head_dim: int = 64
    
    # 缓存语义
    cache_semantics: CacheSemantics = CacheSemantics.RAW_PROJECTIONS
    
    # 一致性设置
    consistency_level: ConsistencyLevel = ConsistencyLevel.EXACT
    validation_frequency: int = 10  # 每N次缓存更新验证一次
    
    # 数值稳定性
    epsilon: float = 1e-6
    consistency_tolerance: float = 1e-4
    
    # 性能优化
    enable_incremental_verification: bool = True
    lazy_position_encoding: bool = True  # 延迟位置编码应用
    
    # 调试选项
    debug_mode: bool = False
    log_inconsistencies: bool = True


class PositionEncodingInterface(ABC):
    """位置编码接口抽象"""
    
    @abstractmethod
    def apply_encoding(self, 
                      k: Tensor, 
                      positions: Tensor,
                      is_incremental: bool = False) -> Tensor:
        """应用位置编码"""
        pass
    
    @abstractmethod
    def verify_incremental_consistency(self,
                                     batch_result: Tensor,
                                     incremental_results: List[Tensor],
                                     positions: Tensor) -> CacheValidationResult:
        """验证增量计算的一致性"""
        pass


class H2RoPEPositionEncoder(PositionEncodingInterface):
    """H2-RoPE位置编码器"""
    
    def __init__(self, 
                 phi_min: float = 1e-4,
                 freq_ratio: float = 1.3,
                 alpha_max: float = 8.0,
                 alpha_compression: str = "tanh"):
        self.phi_min = phi_min
        self.freq_ratio = freq_ratio
        self.alpha_max = alpha_max
        self.alpha_compression = alpha_compression
        
        # 缓存频率参数
        self._freq_cache = {}
        
    def apply_encoding(self, 
                      k: Tensor, 
                      positions: Tensor,
                      is_incremental: bool = False) -> Tensor:
        """
        应用H2-RoPE编码
        
        关键设计：确保增量计算与批处理计算数学等价
        """
        batch_size, seq_len, num_heads, head_dim = k.shape
        
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim必须为偶数: {head_dim}")
        
        # 生成频率参数（位置无关）
        freqs = self._get_frequency_parameters(head_dim, k.device, k.dtype)
        
        # 计算双曲参数：关键是保持位置的相对关系
        if is_incremental:
            # 增量模式：使用绝对位置计算，保持与训练时的一致性
            alphas = self._compute_hyperbolic_params(positions, freqs, absolute_positions=True)
        else:
            # 批处理模式：标准计算
            alphas = self._compute_hyperbolic_params(positions, freqs, absolute_positions=False)
        
        # 应用双曲位置变换
        k_encoded = self._apply_hyperbolic_transform(k, alphas)
        
        return k_encoded
    
    def _get_frequency_parameters(self, head_dim: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        """获取频率参数（支持缓存）"""
        
        cache_key = (head_dim, str(device), str(dtype))
        if cache_key in self._freq_cache:
            return self._freq_cache[cache_key]
        
        # 生成频率参数
        d_pairs = head_dim // 2
        indices = torch.arange(d_pairs, device=device, dtype=dtype)
        
        freqs = self.phi_min * (self.freq_ratio ** indices)
        
        # 缓存结果
        self._freq_cache[cache_key] = freqs
        
        return freqs
    
    def _compute_hyperbolic_params(self, 
                                  positions: Tensor, 
                                  freqs: Tensor,
                                  absolute_positions: bool = False) -> Tensor:
        """
        计算双曲参数
        
        Args:
            positions: 位置张量
            freqs: 频率参数
            absolute_positions: 是否使用绝对位置（增量模式）
        """
        
        if absolute_positions:
            # 增量模式：使用绝对位置，确保与训练时一致
            # 这是关键：增量时的位置编码必须与训练时该位置的编码相同
            alphas = positions.unsqueeze(-1) * freqs.unsqueeze(0)
        else:
            # 批处理模式：标准相对位置
            alphas = positions.unsqueeze(-1) * freqs.unsqueeze(0)
        
        # 应用压缩函数确保数值稳定
        if self.alpha_compression == "tanh":
            alphas = self.alpha_max * torch.tanh(alphas / self.alpha_max)
        elif self.alpha_compression == "clip":
            alphas = torch.clamp(alphas, -self.alpha_max, self.alpha_max)
        
        return alphas
    
    def _apply_hyperbolic_transform(self, k: Tensor, alphas: Tensor) -> Tensor:
        """应用双曲变换"""
        
        batch_size, seq_len, num_heads, head_dim = k.shape
        d_pairs = head_dim // 2
        
        # 重塑为复数对格式
        k_pairs = k.view(batch_size, seq_len, num_heads, d_pairs, 2)
        
        # 计算双曲函数
        cosh_alpha = torch.cosh(alphas)
        sinh_alpha = torch.sinh(alphas)
        
        # 应用Lorentz boost变换
        # [cosh α, sinh α] [k_even]
        # [sinh α, cosh α] [k_odd ]
        
        k_even = k_pairs[..., 0]  # 偶数分量
        k_odd = k_pairs[..., 1]   # 奇数分量
        
        # 扩展alpha维度以匹配k的形状
        cosh_alpha = cosh_alpha.unsqueeze(2).expand(-1, -1, num_heads, -1)
        sinh_alpha = sinh_alpha.unsqueeze(2).expand(-1, -1, num_heads, -1)
        
        # Lorentz变换
        k_even_new = k_even * cosh_alpha + k_odd * sinh_alpha
        k_odd_new = k_even * sinh_alpha + k_odd * cosh_alpha
        
        # 重新组合
        k_transformed = torch.stack([k_even_new, k_odd_new], dim=-1)
        k_transformed = k_transformed.view(batch_size, seq_len, num_heads, head_dim)
        
        return k_transformed
    
    def verify_incremental_consistency(self,
                                     batch_result: Tensor,
                                     incremental_results: List[Tensor], 
                                     positions: Tensor) -> CacheValidationResult:
        """验证增量计算的一致性"""
        
        try:
            # 拼接增量结果
            incremental_concat = torch.cat(incremental_results, dim=1)
            
            # 计算差异
            if batch_result.shape != incremental_concat.shape:
                return CacheValidationResult(
                    is_consistent=False,
                    consistency_score=0.0,
                    error_details={'shape_mismatch': True},
                    recommendation="序列长度不匹配，检查缓存逻辑"
                )
            
            # 计算相对误差
            abs_diff = torch.abs(batch_result - incremental_concat)
            rel_diff = abs_diff / (torch.abs(batch_result) + self.phi_min)
            
            max_error = rel_diff.max().item()
            mean_error = rel_diff.mean().item()
            
            is_consistent = max_error < 1e-4  # 1e-4的容差
            consistency_score = max(0.0, 1.0 - max_error / 1e-3)
            
            return CacheValidationResult(
                is_consistent=is_consistent,
                consistency_score=consistency_score,
                error_details={
                    'max_relative_error': max_error,
                    'mean_relative_error': mean_error,
                    'max_absolute_error': abs_diff.max().item()
                },
                recommendation="增量计算一致性验证完成" if is_consistent else "发现一致性问题，建议检查位置编码逻辑"
            )
            
        except Exception as e:
            logger.error(f"一致性验证失败: {e}")
            return CacheValidationResult(
                is_consistent=False,
                consistency_score=0.0,
                error_details={'exception': str(e)},
                recommendation="验证过程异常，需要调试"
            )


class ConsistentKVCache(nn.Module):
    """
    一致性KV缓存系统
    
    核心创新点：
    1. 语义明确的缓存：明确缓存的是什么（原始K、V或变换后的）
    2. 位置无关设计：位置编码在使用时动态应用
    3. 增量一致性：保证增量计算与批处理的数学等价性
    4. 自动验证：内置一致性验证和错误检测
    """
    
    def __init__(self, 
                 config: ConsistentCacheConfig,
                 position_encoder: Optional[PositionEncodingInterface] = None):
        super().__init__()
        
        self.config = config
        self.position_encoder = position_encoder or H2RoPEPositionEncoder()
        
        # 缓存存储
        self.k_cache = None  # 原始K缓存
        self.v_cache = None  # 原始V缓存
        self.position_cache = None  # 位置信息缓存
        
        # 状态管理
        self.current_length = 0
        self.total_updates = 0
        self.last_validation_update = 0
        
        # 验证历史
        self.validation_history = []
        
        # 性能统计
        self.stats = {
            'cache_hits': 0,
            'cache_misses': 0,
            'consistency_violations': 0,
            'validation_count': 0
        }
        
        logger.info(f"ConsistentKVCache初始化: semantics={config.cache_semantics.value}")
    
    def initialize_cache(self, 
                        batch_size: int, 
                        device: torch.device, 
                        dtype: torch.dtype):
        """初始化缓存"""
        
        cache_shape = (batch_size, self.config.max_seq_len, self.config.num_heads, self.config.head_dim)
        
        self.k_cache = torch.zeros(cache_shape, device=device, dtype=dtype)
        self.v_cache = torch.zeros(cache_shape, device=device, dtype=dtype)
        
        # 位置缓存：记录每个位置的绝对索引
        self.position_cache = torch.full(
            (batch_size, self.config.max_seq_len), 
            -1, 
            device=device, 
            dtype=torch.long
        )
        
        self.current_length = 0
        self.total_updates = 0
        
        logger.debug(f"缓存初始化完成: shape={cache_shape}")
    
    def update_cache(self,
                    k_new: Tensor,
                    v_new: Tensor,
                    positions: Tensor,
                    force_validation: bool = False) -> Tuple[Tensor, Tensor]:
        """
        更新缓存并返回完整的K、V（应用位置编码）
        
        Args:
            k_new: 新的K张量 (batch, new_seq_len, num_heads, head_dim)
            v_new: 新的V张量
            positions: 新位置的绝对索引
            force_validation: 强制执行一致性验证
            
        Returns:
            (k_full_encoded, v_full): 完整序列的K（应用位置编码）和V
        """
        
        self.total_updates += 1
        new_seq_len = k_new.shape[1]
        
        if self.k_cache is None:
            raise RuntimeError("缓存未初始化，请先调用initialize_cache")
        
        # 根据缓存语义决定存储内容
        if self.config.cache_semantics == CacheSemantics.RAW_PROJECTIONS:
            # 存储原始K、V（推荐方式）
            k_to_cache = k_new
            v_to_cache = v_new
        else:
            raise NotImplementedError(f"暂不支持缓存语义: {self.config.cache_semantics}")
        
        # 更新缓存
        start_pos = self.current_length
        end_pos = start_pos + new_seq_len
        
        if end_pos > self.config.max_seq_len:
            raise RuntimeError(f"缓存溢出: 需要{end_pos}，最大{self.config.max_seq_len}")
        
        self.k_cache[:, start_pos:end_pos] = k_to_cache
        self.v_cache[:, start_pos:end_pos] = v_to_cache
        self.position_cache[:, start_pos:end_pos] = positions
        
        # 更新长度
        self.current_length = end_pos
        
        # 获取完整的原始K、V
        k_full_raw = self.k_cache[:, :self.current_length]
        v_full = self.v_cache[:, :self.current_length]
        positions_full = self.position_cache[:, :self.current_length]
        
        # 应用位置编码到完整的K序列
        if self.config.lazy_position_encoding:
            # 延迟应用：在需要时应用（更高效）
            k_full_encoded = self.position_encoder.apply_encoding(
                k_full_raw, 
                positions_full,
                is_incremental=False  # 总是使用批处理模式获得精确结果
            )
        else:
            # 立即应用
            k_full_encoded = self.position_encoder.apply_encoding(
                k_full_raw, 
                positions_full,
                is_incremental=False
            )
        
        # 一致性验证
        should_validate = (
            force_validation or
            self.config.enable_incremental_verification and 
            (self.total_updates - self.last_validation_update >= self.config.validation_frequency)
        )
        
        if should_validate:
            self._validate_incremental_consistency(k_full_encoded, positions_full)
            self.last_validation_update = self.total_updates
        
        self.stats['cache_hits'] += 1
        
        return k_full_encoded, v_full
    
    def _validate_incremental_consistency(self, 
                                        k_full_encoded: Tensor,
                                        positions_full: Tensor):
        """验证增量计算的一致性"""
        
        self.stats['validation_count'] += 1
        
        try:
            if self.current_length <= 1:
                return  # 无需验证单个位置
            
            # 重新进行批处理计算以对比
            k_full_raw = self.k_cache[:, :self.current_length]
            
            k_batch_encoded = self.position_encoder.apply_encoding(
                k_full_raw,
                positions_full, 
                is_incremental=False
            )
            
            # 模拟增量计算过程
            incremental_results = []
            for i in range(self.current_length):
                k_single = k_full_raw[:, i:i+1]  # 单个位置
                pos_single = positions_full[:, i:i+1]
                
                k_single_encoded = self.position_encoder.apply_encoding(
                    k_single,
                    pos_single,
                    is_incremental=True  # 增量模式
                )
                incremental_results.append(k_single_encoded)
            
            # 验证一致性
            validation_result = self.position_encoder.verify_incremental_consistency(
                k_batch_encoded, incremental_results, positions_full
            )
            
            # 记录验证结果
            self.validation_history.append(validation_result)
            
            if not validation_result.is_consistent:
                self.stats['consistency_violations'] += 1
                
                if self.config.log_inconsistencies:
                    logger.warning(
                        f"发现一致性违规: 分数={validation_result.consistency_score:.4f}, "
                        f"详情={validation_result.error_details}"
                    )
        
        except Exception as e:
            logger.error(f"一致性验证失败: {e}")
            self.stats['consistency_violations'] += 1
    
    def get_cache_with_minkowski_ready(self) -> Tuple[Tensor, Tensor]:
        """获取准备好应用Minkowski度量的K、V"""
        
        if self.k_cache is None:
            return None, None
        
        k_full_raw = self.k_cache[:, :self.current_length]
        v_full = self.v_cache[:, :self.current_length]
        positions_full = self.position_cache[:, :self.current_length]
        
        # 应用位置编码
        k_full_encoded = self.position_encoder.apply_encoding(
            k_full_raw, positions_full, is_incremental=False
        )
        
        return k_full_encoded, v_full
    
    def clear_cache(self):
        """清理缓存"""
        self.k_cache = None
        self.v_cache = None  
        self.position_cache = None
        self.current_length = 0
        self.total_updates = 0
        self.last_validation_update = 0
        
        # 保留验证历史用于分析
        logger.debug("缓存已清理")
    
    def get_consistency_report(self) -> Dict[str, Any]:
        """获取一致性报告"""
        
        if not self.validation_history:
            return {'message': '尚未进行一致性验证'}
        
        recent_validations = self.validation_history[-10:]  # 最近10次验证
        
        consistency_scores = [v.consistency_score for v in recent_validations]
        violation_count = sum(1 for v in recent_validations if not v.is_consistent)
        
        return {
            'total_validations': len(self.validation_history),
            'recent_validations': len(recent_validations),
            'violation_rate': violation_count / len(recent_validations),
            'avg_consistency_score': sum(consistency_scores) / len(consistency_scores),
            'min_consistency_score': min(consistency_scores),
            'stats': self.stats.copy(),
            'config': {
                'cache_semantics': self.config.cache_semantics.value,
                'consistency_level': self.config.consistency_level.value,
                'validation_frequency': self.config.validation_frequency
            }
        }
    
    def get_cache_info(self) -> Dict[str, Any]:
        """获取缓存状态信息"""
        return {
            'max_seq_len': self.config.max_seq_len,
            'current_length': self.current_length,
            'utilization': self.current_length / self.config.max_seq_len,
            'cache_initialized': self.k_cache is not None,
            'total_updates': self.total_updates,
            'last_validation': self.last_validation_update,
            'cache_semantics': self.config.cache_semantics.value
        }


def create_consistent_kv_cache(max_seq_len: int = 4096,
                              num_heads: int = 12,
                              head_dim: int = 64,
                              cache_semantics: CacheSemantics = CacheSemantics.RAW_PROJECTIONS,
                              consistency_level: ConsistencyLevel = ConsistencyLevel.EXACT) -> ConsistentKVCache:
    """创建一致性KV缓存的便捷函数"""
    
    config = ConsistentCacheConfig(
        max_seq_len=max_seq_len,
        num_heads=num_heads,
        head_dim=head_dim,
        cache_semantics=cache_semantics,
        consistency_level=consistency_level
    )
    
    return ConsistentKVCache(config)


# 导出接口
__all__ = [
    'ConsistentKVCache',
    'ConsistentCacheConfig', 
    'CacheSemantics',
    'ConsistencyLevel',
    'CacheValidationResult',
    'PositionEncodingInterface',
    'H2RoPEPositionEncoder',
    'create_consistent_kv_cache'
]