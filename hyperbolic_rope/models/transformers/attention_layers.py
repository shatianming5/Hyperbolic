"""
H2-RoPE多头注意力层

集成H2-RoPE的高效多头注意力实现：
- 支持1D和2D位置编码
- Flash-Attention兼容
- KV-Cache支持
- 消融研究变体
"""

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from typing import Optional, Tuple, Union, Dict, Any
import math
import warnings
from dataclasses import dataclass
from enum import Enum

# 导入位置编码模块
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from position_encodings import (
    H1DRoPE, H1DRoPEConfig,
    H2DRoPE, H2DRoPEConfig, 
    HybridRoPE, HybridRoPEConfig,
    ClassicalRoPE, ClassicalRoPE2D
)
from position_encodings.rope_utils import (
    FlashAttentionWrapper,
    KVCacheManager,
    performance_profiler
)


class PositionEncodingType(Enum):
    """位置编码类型"""
    NONE = "none"                    # 不使用位置编码
    CLASSICAL_1D = "classical_1d"    # 经典1D RoPE
    CLASSICAL_2D = "classical_2d"    # 经典2D RoPE
    H2ROPE_1D = "h2rope_1d"         # H2-RoPE 1D
    H2ROPE_2D = "h2rope_2d"         # H2-RoPE 2D
    HYBRID_1D = "hybrid_1d"         # 混合1D
    HYBRID_2D = "hybrid_2d"         # 混合2D


@dataclass
class H2AttentionConfig:
    """H2注意力层配置"""
    
    # 基础参数
    d_model: int = 768
    num_heads: int = 12
    head_dim: Optional[int] = None  # 默认为d_model // num_heads
    
    # 位置编码配置
    position_encoding_type: PositionEncodingType = PositionEncodingType.H2ROPE_1D
    rope_config: Optional[Dict] = None  # 位置编码的具体配置
    
    # 注意力参数
    attention_dropout: float = 0.1
    use_bias: bool = True
    scale_factor: Optional[float] = None  # 默认为1/sqrt(head_dim)
    
    # Flash-Attention选项
    use_flash_attention: bool = True
    flash_attention_dropout: float = 0.0
    
    # KV-Cache选项
    use_kv_cache: bool = False
    max_seq_len_cache: int = 4096
    
    # 高级选项
    use_rotary_scaling: bool = True  # 是否使用RoPE缩放
    rope_theta: float = 10000.0      # RoPE基础频率
    
    # 消融研究选项
    ablation_mode: str = "none"      # none, no_rope, only_rope, only_minkowski
    
    # 调试选项
    debug_mode: bool = False
    profile_performance: bool = False


class H2MultiHeadAttention(nn.Module):
    """
    H2-RoPE多头注意力层
    
    集成H2-RoPE位置编码的高效多头注意力：
    1. 支持多种位置编码类型
    2. Flash-Attention兼容
    3. KV-Cache支持
    4. 消融研究友好
    """
    
    def __init__(self, config: H2AttentionConfig):
        super().__init__()
        self.config = config
        
        # 参数验证
        if config.d_model % config.num_heads != 0:
            raise ValueError(f"d_model({config.d_model})必须能被num_heads({config.num_heads})整除")
        
        self.head_dim = config.head_dim or (config.d_model // config.num_heads)
        self.num_heads = config.num_heads
        self.d_model = config.d_model
        
        # 缩放因子
        self.scale_factor = config.scale_factor or (1.0 / math.sqrt(self.head_dim))
        
        # 线性投影层
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=config.use_bias)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=config.use_bias)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=config.use_bias)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=config.use_bias)
        
        # 位置编码
        self.position_encoder = self._create_position_encoder()
        
        # Dropout
        self.attention_dropout = nn.Dropout(config.attention_dropout)
        
        # KV-Cache管理器
        if config.use_kv_cache:
            self.kv_cache_manager = KVCacheManager(
                max_seq_len=config.max_seq_len_cache,
                num_heads=config.num_heads,
                head_dim=self.head_dim
            )
        else:
            self.kv_cache_manager = None
        
        # Flash-Attention包装器
        self.flash_wrapper = FlashAttentionWrapper()
        
        # 调试统计
        if config.debug_mode:
            self.debug_stats = {}
    
    def _create_position_encoder(self) -> Optional[nn.Module]:
        """创建位置编码器"""
        pe_type = self.config.position_encoding_type
        rope_config = self.config.rope_config or {}
        
        if pe_type == PositionEncodingType.NONE:
            return None
        
        elif pe_type == PositionEncodingType.CLASSICAL_1D:
            from position_encodings.classical_rope import ClassicalRoPEConfig, ClassicalRoPE
            config = ClassicalRoPEConfig(
                d_model=self.d_model,
                **rope_config
            )
            return ClassicalRoPE(config)
        
        elif pe_type == PositionEncodingType.CLASSICAL_2D:
            from position_encodings.classical_rope import ClassicalRoPE2DConfig, ClassicalRoPE2D
            config = ClassicalRoPE2DConfig(
                d_model=self.d_model,
                **rope_config
            )
            return ClassicalRoPE2D(config)
        
        elif pe_type == PositionEncodingType.H2ROPE_1D:
            config = H1DRoPEConfig(
                d_model=self.d_model,
                **rope_config
            )
            return H1DRoPE(config)
        
        elif pe_type == PositionEncodingType.H2ROPE_2D:
            config = H2DRoPEConfig(
                d_model=self.d_model,
                **rope_config
            )
            return H2DRoPE(config)
        
        elif pe_type == PositionEncodingType.HYBRID_1D:
            hybrid_config = HybridRoPEConfig(
                d_model=self.d_model,
                dimension_type="1d",
                **rope_config
            )
            return HybridRoPE(hybrid_config)
        
        elif pe_type == PositionEncodingType.HYBRID_2D:
            hybrid_config = HybridRoPEConfig(
                d_model=self.d_model, 
                dimension_type="2d",
                **rope_config
            )
            return HybridRoPE(hybrid_config)
        
        else:
            raise ValueError(f"未知的位置编码类型: {pe_type}")
    
    def _apply_position_encoding(self,
                               q: Tensor,
                               k: Tensor,
                               position_info: Optional[Dict] = None) -> Tuple[Tensor, Tensor]:
        """应用位置编码"""
        if self.position_encoder is None:
            return q, k
        
        # 消融模式处理
        if self.config.ablation_mode == "no_rope":
            return q, k
        elif self.config.ablation_mode == "only_rope" and "h2rope" in self.config.position_encoding_type.value:
            # 只使用经典RoPE部分（对于混合模式）
            pass
        
        # 应用位置编码
        if position_info is None:
            position_info = {}
        
        try:
            return self.position_encoder(q, k, **position_info)
        except Exception as e:
            warnings.warn(f"位置编码应用失败: {e}")
            return q, k
    
    def _reshape_for_attention(self, x: Tensor) -> Tensor:
        """重塑张量为多头注意力格式"""
        batch_size, seq_len, _ = x.shape
        x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)
        return x.transpose(1, 2)  # (batch, num_heads, seq_len, head_dim)
    
    def _reshape_from_attention(self, x: Tensor) -> Tensor:
        """从多头注意力格式恢复"""
        batch_size, num_heads, seq_len, head_dim = x.shape
        x = x.transpose(1, 2).contiguous()  # (batch, seq_len, num_heads, head_dim)
        return x.view(batch_size, seq_len, self.d_model)
    
    def _compute_attention_flash(self,
                               q: Tensor,
                               k: Tensor, 
                               v: Tensor,
                               attention_mask: Optional[Tensor] = None,
                               is_causal: bool = False) -> Tensor:
        """使用Flash-Attention计算注意力"""
        # 重塑为Flash-Attention格式：(batch, seqlen, nheads, headdim)
        batch_size, num_heads, seq_len, head_dim = q.shape
        q_flash = q.transpose(1, 2)  # (batch, seqlen, nheads, headdim)
        k_flash = k.transpose(1, 2)
        v_flash = v.transpose(1, 2)
        
        # 使用Flash-Attention或备用实现
        use_minkowski = "h2rope" in self.config.position_encoding_type.value
        
        if self.flash_wrapper.is_available() and self.config.use_flash_attention:
            output = self.flash_wrapper.apply_flash_attention(
                q_flash, k_flash, v_flash,
                dropout_p=self.config.flash_attention_dropout,
                causal=is_causal,
                use_minkowski=use_minkowski
            )
        else:
            output = self.flash_wrapper.fallback_attention(
                q_flash, k_flash, v_flash,
                attention_mask=attention_mask,
                dropout_p=self.config.flash_attention_dropout,
                causal=is_causal,
                use_minkowski=use_minkowski
            )
        
        # 恢复为标准格式：(batch, nheads, seqlen, headdim)
        return output.transpose(1, 2)
    
    def _compute_attention_standard(self,
                                  q: Tensor,
                                  k: Tensor,
                                  v: Tensor,
                                  attention_mask: Optional[Tensor] = None,
                                  is_causal: bool = False) -> Tensor:
        """标准注意力计算（备用）"""
        # 计算注意力分数
        if "h2rope" in self.config.position_encoding_type.value:
            # 使用Minkowski度量
            from position_encodings.rope_utils import MinkowskiProjection
            scores = torch.matmul(q, MinkowskiProjection.apply_minkowski_signature(k).transpose(-2, -1))
        else:
            # 标准点积
            scores = torch.matmul(q, k.transpose(-2, -1))
        
        scores = scores * self.scale_factor
        
        # 应用掩码
        if is_causal:
            seq_len = q.shape[-2]
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=q.device, dtype=torch.bool),
                diagonal=1
            )
            scores = scores.masked_fill(causal_mask, float('-inf'))
        
        if attention_mask is not None:
            scores = scores + attention_mask
        
        # Softmax
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attention_dropout(attn_weights)
        
        # 应用注意力权重
        output = torch.matmul(attn_weights, v)
        
        return output
    
    def forward(self,
                query: Tensor,
                key: Optional[Tensor] = None,
                value: Optional[Tensor] = None,
                attention_mask: Optional[Tensor] = None,
                position_info: Optional[Dict] = None,
                is_causal: bool = False,
                use_kv_cache: bool = False,
                cache_position: Optional[int] = None) -> Tuple[Tensor, Optional[Dict]]:
        """
        前向传播
        
        Args:
            query: 查询张量，shape: (batch, seq_len, d_model)
            key: 键张量，默认与query相同
            value: 值张量，默认与query相同
            attention_mask: 注意力掩码
            position_info: 位置信息（用于2D位置编码等）
            is_causal: 是否使用因果掩码
            use_kv_cache: 是否使用KV缓存
            cache_position: 缓存位置
        
        Returns:
            (output, cache_info)元组
        """
        if self.config.profile_performance:
            performance_profiler.start_timer('h2_attention_forward')
        
        batch_size, seq_len, _ = query.shape
        
        # 默认情况下key和value与query相同
        if key is None:
            key = query
        if value is None:
            value = query
        
        # 线性投影
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)
        
        # 应用位置编码（在重塑前）
        q_pos, k_pos = self._apply_position_encoding(q, k, position_info)
        
        # 重塑为多头格式
        q_heads = self._reshape_for_attention(q_pos)
        k_heads = self._reshape_for_attention(k_pos)
        v_heads = self._reshape_for_attention(v)
        
        # KV缓存处理
        cache_info = None
        if use_kv_cache and self.kv_cache_manager is not None:
            if self.kv_cache_manager.k_cache is None:
                # 初始化缓存
                self.kv_cache_manager.initialize_cache(batch_size, query.device, query.dtype)
            
            # 更新缓存
            cache_pos = cache_position if cache_position is not None else self.kv_cache_manager.current_length
            k_heads, v_heads = self.kv_cache_manager.update_cache(k_heads, v_heads, cache_pos)
            
            cache_info = self.kv_cache_manager.get_cache_info()
        
        # 计算注意力
        if self.config.use_flash_attention and self.flash_wrapper.is_available():
            attn_output = self._compute_attention_flash(
                q_heads, k_heads, v_heads, attention_mask, is_causal
            )
        else:
            attn_output = self._compute_attention_standard(
                q_heads, k_heads, v_heads, attention_mask, is_causal
            )
        
        # 恢复原始形状并应用输出投影
        output = self._reshape_from_attention(attn_output)
        output = self.out_proj(output)
        
        # 调试信息记录
        if self.config.debug_mode:
            self.debug_stats.update({
                'input_shape': query.shape,
                'output_shape': output.shape,
                'num_heads': self.num_heads,
                'head_dim': self.head_dim,
                'position_encoding_type': self.config.position_encoding_type.value,
                'used_kv_cache': use_kv_cache
            })
        
        if self.config.profile_performance:
            performance_profiler.end_timer('h2_attention_forward')
            performance_profiler.record_memory_usage('h2_attention', query.device)
        
        return output, cache_info
    
    def get_attention_weights(self,
                            query: Tensor,
                            key: Optional[Tensor] = None,
                            attention_mask: Optional[Tensor] = None,
                            position_info: Optional[Dict] = None) -> Tensor:
        """
        获取注意力权重（用于可视化分析）
        """
        if key is None:
            key = query
        
        batch_size, seq_len, _ = query.shape
        
        # 线性投影
        q = self.q_proj(query)
        k = self.k_proj(key)
        
        # 应用位置编码
        q_pos, k_pos = self._apply_position_encoding(q, k, position_info)
        
        # 重塑为多头格式
        q_heads = self._reshape_for_attention(q_pos)
        k_heads = self._reshape_for_attention(k_pos)
        
        # 计算注意力分数
        if "h2rope" in self.config.position_encoding_type.value:
            from position_encodings.rope_utils import MinkowskiProjection
            scores = torch.matmul(q_heads, MinkowskiProjection.apply_minkowski_signature(k_heads).transpose(-2, -1))
        else:
            scores = torch.matmul(q_heads, k_heads.transpose(-2, -1))
        
        scores = scores * self.scale_factor
        
        # 应用掩码
        if attention_mask is not None:
            scores = scores + attention_mask
        
        # Softmax得到注意力权重
        attn_weights = F.softmax(scores, dim=-1)
        
        return attn_weights
    
    def extra_repr(self) -> str:
        """模块字符串表示"""
        return (f'd_model={self.d_model}, '
                f'num_heads={self.num_heads}, '
                f'head_dim={self.head_dim}, '
                f'position_encoding={self.config.position_encoding_type.value}, '
                f'use_flash_attention={self.config.use_flash_attention}')