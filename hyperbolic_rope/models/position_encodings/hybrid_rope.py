"""
Hybrid RoPE - RoPE与H2-RoPE的混合门控机制

支持RoPE和H2-RoPE的灵活混合，用于：
- 渐进式训练和实验
- 消融研究（λ=0为纯H2-RoPE，λ=1为纯RoPE）  
- 多头注意力的细粒度控制
- 训练期间的动态权重调整

数学公式：
s_ij = λ * <Q_rope, K_rope> + (1-λ) * <Q_h2rope, J*K_h2rope>
"""

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from typing import Optional, Tuple, Union, Dict, Any, List
import math
import warnings
from dataclasses import dataclass, field
from enum import Enum

from .hyperbolic_rope_1d import H1DRoPE, H1DRoPEConfig
from .hyperbolic_rope_2d import H2DRoPE, H2DRoPEConfig
from .classical_rope import ClassicalRoPE, ClassicalRoPE2D


class MixingStrategy(Enum):
    """混合策略"""
    FIXED = "fixed"           # 固定权重λ
    LEARNABLE = "learnable"   # 可学习权重
    SCHEDULED = "scheduled"   # 训练时调度
    PER_HEAD = "per_head"     # 每个头独立权重
    DISTANCE_AWARE = "distance_aware"  # 距离感知权重


class ScheduleType(Enum):
    """调度类型"""
    LINEAR = "linear"         # 线性调度
    COSINE = "cosine"        # 余弦调度
    EXPONENTIAL = "exponential"  # 指数调度
    STEP = "step"            # 阶梯调度


@dataclass
class HybridRoPEConfig:
    """Hybrid RoPE配置类"""
    
    # 基础参数
    d_model: int = 768
    num_heads: int = 12
    dimension_type: str = "1d"  # "1d" for text, "2d" for vision
    
    # 混合参数（核心）
    mixing_strategy: MixingStrategy = MixingStrategy.LEARNABLE
    initial_lambda: float = 0.5  # 初始混合权重（λ=1为纯RoPE，λ=0为纯H2-RoPE）
    lambda_range: Tuple[float, float] = (0.0, 1.0)  # 权重范围
    
    # 调度参数（用于scheduled模式）
    schedule_type: ScheduleType = ScheduleType.LINEAR
    schedule_steps: int = 10000  # 调度总步数
    final_lambda: float = 0.2  # 最终权重（倾向H2-RoPE）
    
    # 每头独立参数
    per_head_init_std: float = 0.1  # 每头初始化标准差
    per_head_constraints: bool = True  # 是否约束每头权重在[0,1]范围
    
    # 距离感知参数
    distance_aware_threshold: int = 512  # 距离阈值
    near_lambda: float = 0.8  # 近距离权重（倾向RoPE）
    far_lambda: float = 0.2   # 远距离权重（倾向H2-RoPE）
    
    # 子模块配置
    rope_config: Optional[Dict] = None   # Classical RoPE配置
    h2rope_config: Optional[Dict] = None # H2-RoPE配置
    
    # 高级选项
    use_gating_bias: bool = True  # 使用门控偏置
    temperature: float = 1.0      # softmax温度
    dropout_rate: float = 0.0     # 门控dropout
    
    # 调试选项
    debug_mode: bool = False
    log_mixing_weights: bool = False


class MixingWeightScheduler:
    """混合权重调度器"""
    
    def __init__(self, config: HybridRoPEConfig):
        self.config = config
        self.current_step = 0
    
    def step(self) -> float:
        """获取当前步数的混合权重"""
        if self.current_step >= self.config.schedule_steps:
            return self.config.final_lambda
        
        progress = self.current_step / self.config.schedule_steps
        
        if self.config.schedule_type == ScheduleType.LINEAR:
            lambda_val = self.config.initial_lambda + progress * (
                self.config.final_lambda - self.config.initial_lambda
            )
        elif self.config.schedule_type == ScheduleType.COSINE:
            lambda_val = self.config.final_lambda + 0.5 * (
                self.config.initial_lambda - self.config.final_lambda
            ) * (1 + math.cos(math.pi * progress))
        elif self.config.schedule_type == ScheduleType.EXPONENTIAL:
            decay_rate = math.log(self.config.final_lambda / self.config.initial_lambda)
            lambda_val = self.config.initial_lambda * math.exp(decay_rate * progress)
        elif self.config.schedule_type == ScheduleType.STEP:
            # 阶梯调度：前半程使用initial_lambda，后半程使用final_lambda
            lambda_val = self.config.initial_lambda if progress < 0.5 else self.config.final_lambda
        else:
            raise ValueError(f"未知的调度类型: {self.config.schedule_type}")
        
        # 约束到有效范围
        lambda_val = max(self.config.lambda_range[0], 
                        min(self.config.lambda_range[1], lambda_val))
        
        self.current_step += 1
        return lambda_val
    
    def reset(self):
        """重置调度器"""
        self.current_step = 0


class DistanceAwareMixer:
    """距离感知混合器"""
    
    def __init__(self, config: HybridRoPEConfig):
        self.config = config
    
    def compute_distance_weights(self, 
                                seq_len: int, 
                                device: torch.device,
                                dtype: torch.dtype) -> Tensor:
        """计算距离感知的混合权重"""
        # 创建距离矩阵
        positions = torch.arange(seq_len, device=device, dtype=dtype)
        distances = torch.abs(positions.unsqueeze(0) - positions.unsqueeze(1))  # (seq_len, seq_len)
        
        # 基于距离计算权重
        near_mask = distances <= self.config.distance_aware_threshold
        lambda_weights = torch.where(
            near_mask,
            torch.full_like(distances, self.config.near_lambda),
            torch.full_like(distances, self.config.far_lambda)
        )
        
        return lambda_weights


class HybridRoPE(nn.Module):
    """
    Hybrid RoPE - RoPE与H2-RoPE的混合机制
    
    支持多种混合策略：
    1. 固定权重：λ为常数
    2. 可学习权重：λ为可训练参数
    3. 调度权重：训练过程中动态调整λ
    4. 每头独立：每个注意力头有独立的λ
    5. 距离感知：根据token距离动态调整λ
    """
    
    def __init__(self, config: HybridRoPEConfig):
        super().__init__()
        self.config = config
        
        # 初始化子模块
        self._init_submodules()
        
        # 初始化混合权重
        self._init_mixing_weights()
        
        # 初始化调度器（如果需要）
        if config.mixing_strategy == MixingStrategy.SCHEDULED:
            self.scheduler = MixingWeightScheduler(config)
        else:
            self.scheduler = None
        
        # 距离感知混合器
        if config.mixing_strategy == MixingStrategy.DISTANCE_AWARE:
            self.distance_mixer = DistanceAwareMixer(config)
        else:
            self.distance_mixer = None
        
        # 门控bias（可选）
        if config.use_gating_bias:
            self.gating_bias = nn.Parameter(torch.zeros(1))
        else:
            self.gating_bias = None
        
        # dropout（可选）
        if config.dropout_rate > 0:
            self.dropout = nn.Dropout(config.dropout_rate)
        else:
            self.dropout = None
        
        # 调试统计
        if config.debug_mode:
            self.debug_stats = {}
            self.mixing_history = []
    
    def _init_submodules(self):
        """初始化子模块"""
        # 初始化Classical RoPE
        if self.config.dimension_type == "1d":
            rope_config = self.config.rope_config or {}
            # 这里需要ClassicalRoPE的实现，暂时用占位符
            self.classical_rope = None  # ClassicalRoPE(**rope_config)
        else:  # 2d
            rope_config = self.config.rope_config or {}
            self.classical_rope = None  # ClassicalRoPE2D(**rope_config)
        
        # 初始化H2-RoPE
        if self.config.dimension_type == "1d":
            h2rope_config_dict = self.config.h2rope_config or {}
            h2rope_config = H1DRoPEConfig(**h2rope_config_dict)
            self.h2_rope = H1DRoPE(h2rope_config)
        else:  # 2d
            h2rope_config_dict = self.config.h2rope_config or {}
            h2rope_config = H2DRoPEConfig(**h2rope_config_dict)
            self.h2_rope = H2DRoPE(h2rope_config)
    
    def _init_mixing_weights(self):
        """初始化混合权重"""
        if self.config.mixing_strategy == MixingStrategy.FIXED:
            # 固定权重
            self.register_buffer('lambda_weights', 
                               torch.tensor(self.config.initial_lambda))
        
        elif self.config.mixing_strategy == MixingStrategy.LEARNABLE:
            # 可学习的标量权重
            init_logit = math.log(self.config.initial_lambda / (1 - self.config.initial_lambda))
            self.lambda_logit = nn.Parameter(torch.tensor(init_logit))
        
        elif self.config.mixing_strategy == MixingStrategy.PER_HEAD:
            # 每个头独立的权重
            init_logits = torch.normal(
                math.log(self.config.initial_lambda / (1 - self.config.initial_lambda)),
                self.config.per_head_init_std,
                (self.config.num_heads,)
            )
            self.per_head_logits = nn.Parameter(init_logits)
        
        elif self.config.mixing_strategy == MixingStrategy.SCHEDULED:
            # 调度权重（不需要参数）
            pass
        
        elif self.config.mixing_strategy == MixingStrategy.DISTANCE_AWARE:
            # 距离感知权重（不需要参数）
            pass
        
        else:
            raise ValueError(f"未知的混合策略: {self.config.mixing_strategy}")
    
    def _get_current_lambda(self, 
                          q: Tensor, 
                          k: Tensor,
                          **kwargs) -> Union[Tensor, float]:
        """获取当前的混合权重λ"""
        
        if self.config.mixing_strategy == MixingStrategy.FIXED:
            return self.lambda_weights.item()
        
        elif self.config.mixing_strategy == MixingStrategy.LEARNABLE:
            lambda_val = torch.sigmoid(self.lambda_logit + (self.gating_bias or 0))
            if self.dropout is not None and self.training:
                lambda_val = self.dropout(lambda_val.unsqueeze(0)).squeeze(0)
            return lambda_val
        
        elif self.config.mixing_strategy == MixingStrategy.PER_HEAD:
            lambda_vals = torch.sigmoid(self.per_head_logits + (self.gating_bias or 0))
            if self.dropout is not None and self.training:
                lambda_vals = self.dropout(lambda_vals)
            return lambda_vals  # (num_heads,)
        
        elif self.config.mixing_strategy == MixingStrategy.SCHEDULED:
            return self.scheduler.step()
        
        elif self.config.mixing_strategy == MixingStrategy.DISTANCE_AWARE:
            seq_len = q.shape[1]
            return self.distance_mixer.compute_distance_weights(
                seq_len, q.device, q.dtype
            )
        
        else:
            raise ValueError(f"未知的混合策略: {self.config.mixing_strategy}")
    
    def _apply_classical_rope(self, q: Tensor, k: Tensor, **kwargs) -> Tuple[Tensor, Tensor]:
        """应用Classical RoPE"""
        # TODO: 这里需要实现classical_rope，目前返回原始值
        if self.classical_rope is not None:
            return self.classical_rope(q, k, **kwargs)
        else:
            # 占位符实现：直接返回原始q, k
            return q, k
    
    def _apply_h2_rope(self, q: Tensor, k: Tensor, **kwargs) -> Tuple[Tensor, Tensor]:
        """应用H2-RoPE"""
        return self.h2_rope(q, k, **kwargs)
    
    def _mix_attention_scores(self,
                            q_rope: Tensor,
                            k_rope: Tensor, 
                            q_h2: Tensor,
                            k_h2: Tensor,
                            lambda_weights: Union[Tensor, float]) -> Tuple[Tensor, Tensor]:
        """
        混合注意力分数
        
        实现公式：s_ij = λ * <Q_rope, K_rope> + (1-λ) * <Q_h2rope, J*K_h2rope>
        """
        if isinstance(lambda_weights, (int, float)):
            # 标量权重
            q_mixed = lambda_weights * q_rope + (1 - lambda_weights) * q_h2
            k_mixed = lambda_weights * k_rope + (1 - lambda_weights) * k_h2
        
        elif lambda_weights.dim() == 1 and lambda_weights.shape[0] == self.config.num_heads:
            # 每头权重，需要扩展维度
            batch_size, seq_len, d_model = q_rope.shape
            head_dim = d_model // self.config.num_heads
            
            # 重塑为多头形式
            q_rope_heads = q_rope.view(batch_size, seq_len, self.config.num_heads, head_dim)
            k_rope_heads = k_rope.view(batch_size, seq_len, self.config.num_heads, head_dim)  
            q_h2_heads = q_h2.view(batch_size, seq_len, self.config.num_heads, head_dim)
            k_h2_heads = k_h2.view(batch_size, seq_len, self.config.num_heads, head_dim)
            
            # 应用每头权重
            lambda_expanded = lambda_weights.view(1, 1, self.config.num_heads, 1)
            q_mixed_heads = lambda_expanded * q_rope_heads + (1 - lambda_expanded) * q_h2_heads
            k_mixed_heads = lambda_expanded * k_rope_heads + (1 - lambda_expanded) * k_h2_heads
            
            # 恢复原始形状
            q_mixed = q_mixed_heads.view(batch_size, seq_len, d_model)
            k_mixed = k_mixed_heads.view(batch_size, seq_len, d_model)
        
        elif lambda_weights.dim() == 2:
            # 距离感知权重，需要在注意力分数级别处理
            # 这种情况下，返回两个版本，让外部在注意力计算时混合
            q_mixed = (q_rope, q_h2)  # 返回元组表示需要外部处理
            k_mixed = (k_rope, k_h2)
        
        else:
            raise ValueError(f"不支持的权重形状: {lambda_weights.shape}")
        
        return q_mixed, k_mixed
    
    def forward(self,
                q: Tensor,
                k: Tensor,
                **kwargs) -> Tuple[Tensor, Tensor]:
        """
        前向传播
        
        Args:
            q: 查询张量
            k: 键张量
            **kwargs: 其他参数（位置信息等）
        
        Returns:
            混合后的(q, k)元组
        """
        # 获取混合权重
        lambda_weights = self._get_current_lambda(q, k, **kwargs)
        
        # 应用两种位置编码
        q_rope, k_rope = self._apply_classical_rope(q, k, **kwargs)
        q_h2, k_h2 = self._apply_h2_rope(q, k, **kwargs)
        
        # 混合结果
        q_mixed, k_mixed = self._mix_attention_scores(
            q_rope, k_rope, q_h2, k_h2, lambda_weights
        )
        
        # 调试信息记录
        if self.config.debug_mode:
            if isinstance(lambda_weights, Tensor):
                self.debug_stats['current_lambda'] = lambda_weights.detach().cpu()
            else:
                self.debug_stats['current_lambda'] = lambda_weights
            
            if self.config.log_mixing_weights:
                self.mixing_history.append(self.debug_stats['current_lambda'])
        
        return q_mixed, k_mixed
    
    def get_mixing_weights_summary(self) -> Dict[str, Any]:
        """获取混合权重的统计摘要"""
        summary = {
            'strategy': self.config.mixing_strategy.value,
            'current_step': getattr(self.scheduler, 'current_step', 'N/A')
        }
        
        if self.config.mixing_strategy == MixingStrategy.LEARNABLE:
            current_lambda = torch.sigmoid(self.lambda_logit).item()
            summary['current_lambda'] = current_lambda
        
        elif self.config.mixing_strategy == MixingStrategy.PER_HEAD:
            per_head_lambdas = torch.sigmoid(self.per_head_logits).detach().cpu().numpy()
            summary['per_head_lambdas'] = per_head_lambdas.tolist()
            summary['lambda_mean'] = float(per_head_lambdas.mean())
            summary['lambda_std'] = float(per_head_lambdas.std())
        
        elif self.config.mixing_strategy == MixingStrategy.SCHEDULED:
            if self.scheduler:
                summary['scheduled_lambda'] = self.scheduler.current_step
        
        return summary
    
    def reset_scheduler(self):
        """重置调度器"""
        if self.scheduler:
            self.scheduler.reset()
    
    def extra_repr(self) -> str:
        """模块字符串表示"""
        return (f'mixing_strategy={self.config.mixing_strategy.value}, '
                f'initial_lambda={self.config.initial_lambda}, '
                f'dimension_type={self.config.dimension_type}, '
                f'num_heads={self.config.num_heads}')