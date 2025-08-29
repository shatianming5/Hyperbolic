"""
RoPE工具类

包含H2-RoPE实现需要的各种工具函数和类：
- Flash-Attention兼容层
- KV-Cache支持
- Minkowski投影工具
- 数值稳定性工具
- 性能优化工具
"""

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from typing import Optional, Tuple, Union, Dict, Any, List
import math
import warnings
from dataclasses import dataclass
import time

# 尝试导入Flash-Attention
try:
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    HAS_FLASH_ATTN = True
except ImportError:
    HAS_FLASH_ATTN = False
    flash_attn_func = None
    flash_attn_varlen_func = None


class MinkowskiProjection:
    """
    Minkowski度量投影工具
    
    实现高效的Minkowski度量计算：
    - 对K的奇数维乘以-1
    - 保持与标准注意力机制的接口兼容
    """
    
    @staticmethod
    def apply_minkowski_signature(x: Tensor, dim: int = -1) -> Tensor:
        """
        应用Minkowski签名到张量
        
        Args:
            x: 输入张量，最后一维为特征维
            dim: 要应用签名的维度
        
        Returns:
            应用签名后的张量
        """
        if x.shape[dim] % 2 != 0:
            raise ValueError(f"特征维度{x.shape[dim]}必须是偶数")
        
        # 创建签名模式：[1, -1, 1, -1, ...]
        d_pairs = x.shape[dim] // 2
        signature = torch.tensor([1.0, -1.0], device=x.device, dtype=x.dtype)
        signature = signature.repeat(d_pairs)
        
        # 应用签名
        if dim == -1:
            return x * signature
        else:
            # 处理其他维度
            shape = [1] * x.ndim
            shape[dim] = -1
            signature = signature.view(shape)
            return x * signature
    
    @staticmethod
    def minkowski_dot_product(q: Tensor, k: Tensor) -> Tensor:
        """
        计算Minkowski点积
        
        Args:
            q: 查询张量，shape: (..., d_model)
            k: 键张量，shape: (..., d_model)
            
        Returns:
            Minkowski点积结果
        """
        # 对k应用Minkowski签名
        k_minkowski = MinkowskiProjection.apply_minkowski_signature(k)
        
        # 计算点积
        return torch.sum(q * k_minkowski, dim=-1)
    
    @staticmethod
    def prepare_for_flash_attention(q: Tensor, k: Tensor) -> Tuple[Tensor, Tensor]:
        """
        为Flash-Attention准备Minkowski度量的Q和K
        
        通过预先应用签名，使得后续可以使用标准的Flash-Attention接口
        """
        # 对K应用Minkowski签名
        k_prepared = MinkowskiProjection.apply_minkowski_signature(k)
        
        return q, k_prepared


class RoPECache:
    """
    通用RoPE缓存系统
    
    支持：
    - 多种位置编码类型的缓存
    - 动态尺寸适应
    - 内存优化
    """
    
    def __init__(self, max_cache_size: int = 1000):
        self.max_cache_size = max_cache_size
        self.caches = {}
        self.access_times = {}
        self.access_counter = 0
    
    def get_cache(self, cache_type: str, cache_key: Any) -> Optional[Any]:
        """获取缓存值"""
        if cache_type not in self.caches:
            return None
        
        if cache_key in self.caches[cache_type]:
            # 更新访问时间
            self.access_times[(cache_type, cache_key)] = self.access_counter
            self.access_counter += 1
            return self.caches[cache_type][cache_key]
        
        return None
    
    def set_cache(self, cache_type: str, cache_key: Any, value: Any):
        """设置缓存值"""
        if cache_type not in self.caches:
            self.caches[cache_type] = {}
        
        # 检查缓存大小限制
        total_entries = sum(len(cache) for cache in self.caches.values())
        if total_entries >= self.max_cache_size:
            self._evict_oldest()
        
        self.caches[cache_type][cache_key] = value
        self.access_times[(cache_type, cache_key)] = self.access_counter
        self.access_counter += 1
    
    def _evict_oldest(self):
        """驱逐最旧的缓存项"""
        if not self.access_times:
            return
        
        # 找到最旧的缓存项
        oldest_key = min(self.access_times.keys(), 
                        key=lambda k: self.access_times[k])
        cache_type, cache_key = oldest_key
        
        # 删除缓存项
        if cache_type in self.caches and cache_key in self.caches[cache_type]:
            del self.caches[cache_type][cache_key]
        del self.access_times[oldest_key]
    
    def clear_cache(self, cache_type: Optional[str] = None):
        """清理缓存"""
        if cache_type is None:
            self.caches.clear()
            self.access_times.clear()
        else:
            if cache_type in self.caches:
                # 清理特定类型的缓存
                for cache_key in list(self.caches[cache_type].keys()):
                    del self.access_times[(cache_type, cache_key)]
                del self.caches[cache_type]
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """获取缓存统计"""
        total_entries = sum(len(cache) for cache in self.caches.values())
        cache_sizes = {cache_type: len(cache) for cache_type, cache in self.caches.items()}
        
        return {
            'total_entries': total_entries,
            'cache_sizes': cache_sizes,
            'max_cache_size': self.max_cache_size,
            'utilization': total_entries / self.max_cache_size if self.max_cache_size > 0 else 0
        }


class FlashAttentionWrapper:
    """
    Flash-Attention包装器
    
    提供与H2-RoPE兼容的Flash-Attention接口
    """
    
    @staticmethod
    def is_available() -> bool:
        """检查Flash-Attention是否可用"""
        return HAS_FLASH_ATTN
    
    @staticmethod
    def apply_flash_attention(q: Tensor,
                            k: Tensor, 
                            v: Tensor,
                            attention_mask: Optional[Tensor] = None,
                            dropout_p: float = 0.0,
                            causal: bool = False,
                            use_minkowski: bool = False) -> Tensor:
        """
        应用Flash-Attention
        
        Args:
            q: 查询张量，shape: (batch, seqlen, nheads, headdim)
            k: 键张量，shape: (batch, seqlen, nheads, headdim)  
            v: 值张量，shape: (batch, seqlen, nheads, headdim)
            attention_mask: 注意力掩码
            dropout_p: dropout概率
            causal: 是否使用因果掩码
            use_minkowski: 是否使用Minkowski度量
        
        Returns:
            注意力输出
        """
        if not HAS_FLASH_ATTN:
            raise RuntimeError("Flash-Attention不可用，请安装flash-attn包")
        
        # 如果使用Minkowski度量，预处理K
        if use_minkowski:
            q, k = MinkowskiProjection.prepare_for_flash_attention(q, k)
        
        # 调用Flash-Attention
        return flash_attn_func(
            q, k, v,
            dropout_p=dropout_p,
            causal=causal
        )
    
    @staticmethod 
    def fallback_attention(q: Tensor,
                          k: Tensor,
                          v: Tensor,
                          attention_mask: Optional[Tensor] = None,
                          dropout_p: float = 0.0,
                          causal: bool = False,
                          use_minkowski: bool = False) -> Tensor:
        """
        备用注意力实现（当Flash-Attention不可用时）
        """
        batch_size, seq_len, num_heads, head_dim = q.shape
        
        # 重塑为标准注意力格式
        q = q.transpose(1, 2)  # (batch, nheads, seqlen, headdim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # 计算注意力分数
        if use_minkowski:
            # 使用Minkowski点积
            k_minkowski = MinkowskiProjection.apply_minkowski_signature(k)
            scores = torch.matmul(q, k_minkowski.transpose(-2, -1))
        else:
            scores = torch.matmul(q, k.transpose(-2, -1))
        
        scores = scores / math.sqrt(head_dim)
        
        # 应用掩码
        if causal:
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=q.device, dtype=torch.bool),
                diagonal=1
            )
            scores.masked_fill_(causal_mask, float('-inf'))
        
        if attention_mask is not None:
            scores = scores + attention_mask
        
        # Softmax
        attn_weights = F.softmax(scores, dim=-1)
        
        # Dropout
        if dropout_p > 0:
            attn_weights = F.dropout(attn_weights, p=dropout_p, training=True)
        
        # 应用注意力权重
        output = torch.matmul(attn_weights, v)
        
        # 恢复原始形状
        output = output.transpose(1, 2)  # (batch, seqlen, nheads, headdim)
        
        return output


class KVCacheManager:
    """
    KV缓存管理器
    
    支持H2-RoPE的KV缓存机制：
    - 增量更新
    - 位置编码预应用
    - 内存优化
    """
    
    def __init__(self, max_seq_len: int, num_heads: int, head_dim: int):
        self.max_seq_len = max_seq_len
        self.num_heads = num_heads
        self.head_dim = head_dim
        
        # 缓存存储
        self.k_cache = None
        self.v_cache = None
        self.current_length = 0
    
    def initialize_cache(self, batch_size: int, device: torch.device, dtype: torch.dtype):
        """初始化缓存"""
        cache_shape = (batch_size, self.max_seq_len, self.num_heads, self.head_dim)
        
        self.k_cache = torch.zeros(cache_shape, device=device, dtype=dtype)
        self.v_cache = torch.zeros(cache_shape, device=device, dtype=dtype)
        self.current_length = 0
    
    def update_cache(self, k: Tensor, v: Tensor, position: int) -> Tuple[Tensor, Tensor]:
        """
        更新缓存并返回完整的K、V
        
        Args:
            k: 新的键张量，shape: (batch, 1, nheads, headdim) 或 (batch, seqlen, nheads, headdim)
            v: 新的值张量
            position: 插入位置
        
        Returns:
            完整的(k_full, v_full)
        """
        seq_len = k.shape[1]
        
        # 更新缓存
        self.k_cache[:, position:position+seq_len] = k
        self.v_cache[:, position:position+seq_len] = v
        
        # 更新当前长度
        self.current_length = max(self.current_length, position + seq_len)
        
        # 返回当前有效的完整序列
        k_full = self.k_cache[:, :self.current_length]
        v_full = self.v_cache[:, :self.current_length]
        
        return k_full, v_full
    
    def get_cache(self) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        """获取当前缓存"""
        if self.k_cache is None:
            return None, None
        
        return self.k_cache[:, :self.current_length], self.v_cache[:, :self.current_length]
    
    def clear_cache(self):
        """清理缓存"""
        self.k_cache = None
        self.v_cache = None
        self.current_length = 0
    
    def get_cache_info(self) -> Dict[str, Any]:
        """获取缓存信息"""
        return {
            'max_seq_len': self.max_seq_len,
            'current_length': self.current_length,
            'utilization': self.current_length / self.max_seq_len if self.max_seq_len > 0 else 0,
            'cache_initialized': self.k_cache is not None
        }


class PerformanceProfiler:
    """
    性能分析器
    
    用于分析H2-RoPE的性能特征：
    - 计算时间统计
    - 内存使用监控
    - 吞吐量测量
    """
    
    def __init__(self):
        self.timings = {}
        self.counters = {}
        self.memory_usage = {}
    
    def start_timer(self, name: str):
        """开始计时"""
        if name not in self.timings:
            self.timings[name] = []
        self.start_times = getattr(self, 'start_times', {})
        self.start_times[name] = time.perf_counter()
    
    def end_timer(self, name: str):
        """结束计时"""
        if hasattr(self, 'start_times') and name in self.start_times:
            elapsed = time.perf_counter() - self.start_times[name]
            self.timings[name].append(elapsed)
            del self.start_times[name]
    
    def increment_counter(self, name: str, value: int = 1):
        """增加计数器"""
        self.counters[name] = self.counters.get(name, 0) + value
    
    def record_memory_usage(self, name: str, device: torch.device):
        """记录内存使用"""
        if device.type == 'cuda':
            memory_allocated = torch.cuda.memory_allocated(device) / 1024**2  # MB
            memory_reserved = torch.cuda.memory_reserved(device) / 1024**2   # MB
            
            self.memory_usage[name] = {
                'allocated_mb': memory_allocated,
                'reserved_mb': memory_reserved,
                'timestamp': time.time()
            }
    
    def get_timing_stats(self, name: str) -> Dict[str, float]:
        """获取计时统计"""
        if name not in self.timings or not self.timings[name]:
            return {}
        
        timings = self.timings[name]
        return {
            'mean': sum(timings) / len(timings),
            'min': min(timings),
            'max': max(timings),
            'total': sum(timings),
            'count': len(timings)
        }
    
    def get_summary_report(self) -> Dict[str, Any]:
        """获取性能摘要报告"""
        report = {
            'timing_stats': {name: self.get_timing_stats(name) 
                           for name in self.timings.keys()},
            'counters': self.counters.copy(),
            'memory_usage': self.memory_usage.copy()
        }
        
        return report
    
    def reset(self):
        """重置所有统计"""
        self.timings.clear()
        self.counters.clear()
        self.memory_usage.clear()
        if hasattr(self, 'start_times'):
            self.start_times.clear()


# 全局性能分析器实例
performance_profiler = PerformanceProfiler()