"""
统一Minkowski嵌入模块
解决多模态位置空间统一化的核心数学问题

核心数学理论：
- 将1D H2-RoPE (R^{1,1}) 和2D H2-RoPE (R^{2,2}) 统一映射到4D Minkowski空间
- 保持Minkowski度量的几何性质
- 支持跨模态注意力的数学一致性
- 提供数值稳定的实现

数学基础：
1. Minkowski空间嵌入：将低维双曲空间保度量嵌入到高维空间
2. 非简并性保持：确保嵌入后仍保持位置编码的区分性
3. 梯度兼容性：保证反向传播的数学正确性
"""

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from typing import Optional, Tuple, Union, Dict, Any
import math
import warnings
from dataclasses import dataclass
import logging

from .hyperbolic_rope_1d import H1DRoPEConfig, NumericalStabilizer, EPSILON
from .hyperbolic_rope_2d import H2DRoPEConfig


logger = logging.getLogger(__name__)


@dataclass
class UnifiedMinkowskiConfig:
    """统一Minkowski嵌入配置"""
    
    # 基础参数
    target_dim: int = 4  # 统一的目标维度（4D Minkowski空间）
    d_model: int = 768   # 模型维度
    
    # 嵌入策略
    preserve_metric: bool = True      # 严格保持度量
    enable_gradient_flow: bool = True # 优化梯度流动
    
    # 数值稳定性
    epsilon: float = EPSILON
    min_norm_threshold: float = 1e-8  # 最小范数阈值（防止退化）
    
    # 验证选项
    enable_verification: bool = True   # 启用数学验证
    verification_tolerance: float = 1e-4  # 验证容差
    
    # 调试选项
    debug_mode: bool = False
    log_statistics: bool = False


class MetricVerificationError(Exception):
    """度量验证异常"""
    pass


class UnifiedMinkowskiEmbedding(nn.Module):
    """
    统一Minkowski嵌入层
    
    将1D和2D位置编码统一映射到4D Minkowski空间，
    解决多模态Transformer中位置编码不兼容的核心数学问题。
    
    数学原理：
    - 1D嵌入：R^{1,1} → R^{2,2} 保持Minkowski度量
    - 2D规范：R^{2,2} → R^{2,2} 标准化度量表示
    - 交叉验证：确保嵌入的数学一致性
    """
    
    def __init__(self, config: UnifiedMinkowskiConfig):
        super().__init__()
        self.config = config
        
        # 参数验证
        if config.target_dim % 2 != 0:
            raise ValueError(f"target_dim必须为偶数（当前：{config.target_dim}）")
        if config.target_dim < 4:
            raise ValueError(f"target_dim必须至少为4（当前：{config.target_dim}）")
        
        self.num_pairs = config.target_dim // 2
        
        # 创建嵌入变换
        self._setup_embedding_transforms()
        
        # 数值稳定器
        self.stabilizer = NumericalStabilizer()
        
        # 统计信息
        self.stats = {
            'embeddings_computed': 0,
            'verification_failures': 0,
            'numerical_warnings': 0
        }
        
        logger.info(f"UnifiedMinkowskiEmbedding初始化完成: target_dim={config.target_dim}")
    
    def _setup_embedding_transforms(self):
        """设置嵌入变换矩阵"""
        
        # 1D到4D的嵌入变换
        # 数学：将 (q₀, q₁) 映射到 (q₀, q₁, 0, 0)，但需要保证非简并
        self.embed_1d_linear = nn.Linear(2, self.config.target_dim, bias=False)
        
        # 初始化为标准嵌入
        with torch.no_grad():
            # 前两个维度直接映射
            self.embed_1d_linear.weight[0, 0] = 1.0  # q₀ → unified_q₀
            self.embed_1d_linear.weight[1, 1] = 1.0  # q₁ → unified_q₁
            
            # 后续维度设置为小的随机值，避免完全退化
            if self.config.target_dim > 2:
                nn.init.normal_(self.embed_1d_linear.weight[2:, :], mean=0.0, std=0.01)
        
        # 2D到4D的规范化变换（如果target_dim > 4）
        if self.config.target_dim > 4:
            self.embed_2d_linear = nn.Linear(4, self.config.target_dim, bias=False)
            
            with torch.no_grad():
                # 前4个维度直接映射
                self.embed_2d_linear.weight[:4, :4] = torch.eye(4)
                # 额外维度小随机初始化
                if self.config.target_dim > 4:
                    nn.init.normal_(self.embed_2d_linear.weight[4:, :], mean=0.0, std=0.01)
        else:
            self.embed_2d_linear = nn.Identity()
        
        # Minkowski度量张量：(1, -1, 1, -1, ...)
        minkowski_signature = torch.tensor(
            [1.0, -1.0] * self.num_pairs, 
            dtype=torch.float32
        )
        self.register_buffer('minkowski_metric', minkowski_signature)
    
    def embed_1d_to_unified(self, pos_1d: Tensor) -> Tensor:
        """
        将1D位置编码嵌入到统一4D空间
        
        Args:
            pos_1d: 1D位置编码 (batch, seq_len, 2)
            
        Returns:
            unified_pos: 统一位置编码 (batch, seq_len, target_dim)
        """
        batch_size, seq_len, dim_1d = pos_1d.shape
        
        if dim_1d != 2:
            raise ValueError(f"1D位置编码必须是2维，得到{dim_1d}维")
        
        # 应用线性嵌入变换
        unified_pos = self.embed_1d_linear(pos_1d)  # (batch, seq_len, target_dim)
        
        # 数值稳定性处理
        unified_pos = self._stabilize_embedding(unified_pos, "1d")
        
        # 验证嵌入质量
        if self.config.enable_verification:
            self._verify_1d_embedding(pos_1d, unified_pos)
        
        self.stats['embeddings_computed'] += 1
        
        return unified_pos
    
    def embed_2d_to_unified(self, pos_2d: Tensor) -> Tensor:
        """
        将2D位置编码映射到统一4D空间
        
        Args:
            pos_2d: 2D位置编码 (batch, num_patches, 4)
            
        Returns:
            unified_pos: 统一位置编码 (batch, num_patches, target_dim)
        """
        batch_size, num_patches, dim_2d = pos_2d.shape
        
        if dim_2d != 4:
            raise ValueError(f"2D位置编码必须是4维，得到{dim_2d}维")
        
        # 应用变换（可能是恒等变换）
        if self.config.target_dim == 4:
            unified_pos = pos_2d  # 直接使用
        else:
            unified_pos = self.embed_2d_linear(pos_2d)  # 扩展维度
        
        # 数值稳定性处理
        unified_pos = self._stabilize_embedding(unified_pos, "2d")
        
        # 验证嵌入质量
        if self.config.enable_verification:
            self._verify_2d_embedding(pos_2d, unified_pos)
        
        self.stats['embeddings_computed'] += 1
        
        return unified_pos
    
    def _stabilize_embedding(self, embedded_pos: Tensor, source_type: str) -> Tensor:
        """数值稳定性处理"""
        
        # 检查数值范围
        if torch.isnan(embedded_pos).any():
            self.stats['numerical_warnings'] += 1
            warnings.warn(f"检测到NaN值在{source_type}嵌入中")
            embedded_pos = torch.nan_to_num(embedded_pos, nan=0.0)
        
        if torch.isinf(embedded_pos).any():
            self.stats['numerical_warnings'] += 1
            warnings.warn(f"检测到Inf值在{source_type}嵌入中")
            embedded_pos = torch.clamp(embedded_pos, min=-1e6, max=1e6)
        
        # 检查Minkowski范数退化
        minkowski_norms = self.compute_minkowski_norms(embedded_pos)
        degenerate_mask = torch.abs(minkowski_norms) < self.config.min_norm_threshold
        
        if degenerate_mask.any():
            self.stats['numerical_warnings'] += 1
            # 添加小的随机扰动避免退化
            noise = torch.randn_like(embedded_pos) * self.config.epsilon
            embedded_pos = torch.where(
                degenerate_mask.unsqueeze(-1), 
                embedded_pos + noise, 
                embedded_pos
            )
        
        return embedded_pos
    
    def compute_minkowski_norms(self, pos: Tensor) -> Tensor:
        """计算Minkowski范数：||v||²_M = Σ vᵢ² ηᵢᵢ"""
        # pos shape: (..., target_dim)
        squared_pos = pos * pos  # 逐元素平方
        metric = self.minkowski_metric.view(1, 1, -1)  # 广播形状
        
        # Minkowski范数平方
        minkowski_norm_sq = torch.sum(squared_pos * metric, dim=-1)
        
        return minkowski_norm_sq
    
    def compute_minkowski_inner_product(self, pos1: Tensor, pos2: Tensor) -> Tensor:
        """计算Minkowski内积：<u,v>_M = Σ uᵢvᵢ ηᵢᵢ"""
        # pos1, pos2 shape: (..., target_dim)
        
        if pos1.shape != pos2.shape:
            raise ValueError(f"位置编码形状不匹配: {pos1.shape} vs {pos2.shape}")
        
        metric = self.minkowski_metric.view(1, 1, -1)  # 广播形状
        element_products = pos1 * pos2 * metric
        
        return torch.sum(element_products, dim=-1)
    
    def _verify_1d_embedding(self, original_1d: Tensor, embedded_4d: Tensor):
        """验证1D嵌入的数学正确性"""
        try:
            # 验证1：保持原始1D的相对距离结构
            batch_size, seq_len = original_1d.shape[:2]
            
            if seq_len > 1:
                # 计算原始1D的相邻位置内积
                orig_inner = torch.sum(original_1d[:, :-1] * original_1d[:, 1:] * 
                                     torch.tensor([1.0, -1.0], device=original_1d.device), dim=-1)
                
                # 计算嵌入后的相邻位置内积
                embed_inner = self.compute_minkowski_inner_product(
                    embedded_4d[:, :-1], embedded_4d[:, 1:]
                )
                
                # 验证相对误差
                relative_error = torch.abs(orig_inner - embed_inner) / (torch.abs(orig_inner) + self.config.epsilon)
                max_error = relative_error.max().item()
                
                if max_error > self.config.verification_tolerance:
                    self.stats['verification_failures'] += 1
                    if self.config.debug_mode:
                        raise MetricVerificationError(
                            f"1D嵌入破坏了度量结构: max_error={max_error:.6f}"
                        )
                    else:
                        warnings.warn(f"1D嵌入度量误差较大: {max_error:.6f}")
            
            # 验证2：确保嵌入的前两维保持1D结构
            front_two_dims = embedded_4d[..., :2]
            reconstruction_error = torch.abs(front_two_dims - original_1d).max().item()
            
            if reconstruction_error > self.config.verification_tolerance:
                self.stats['verification_failures'] += 1
                warnings.warn(f"1D嵌入重构误差: {reconstruction_error:.6f}")
                
        except Exception as e:
            self.stats['verification_failures'] += 1
            logger.error(f"1D嵌入验证失败: {e}")
            if self.config.debug_mode:
                raise
    
    def _verify_2d_embedding(self, original_2d: Tensor, embedded_4d: Tensor):
        """验证2D嵌入的数学正确性"""
        try:
            # 对于target_dim=4的情况，应该是恒等映射
            if self.config.target_dim == 4:
                identity_error = torch.abs(embedded_4d - original_2d).max().item()
                if identity_error > self.config.epsilon:
                    self.stats['verification_failures'] += 1
                    warnings.warn(f"2D恒等映射误差: {identity_error:.6f}")
            
            else:
                # 对于扩展维度的情况，验证前4维保持不变
                front_four_dims = embedded_4d[..., :4]
                reconstruction_error = torch.abs(front_four_dims - original_2d).max().item()
                
                if reconstruction_error > self.config.verification_tolerance:
                    self.stats['verification_failures'] += 1
                    warnings.warn(f"2D嵌入重构误差: {reconstruction_error:.6f}")
            
        except Exception as e:
            self.stats['verification_failures'] += 1
            logger.error(f"2D嵌入验证失败: {e}")
            if self.config.debug_mode:
                raise
    
    def forward(self, 
                text_pos_1d: Optional[Tensor] = None,
                vision_pos_2d: Optional[Tensor] = None) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        """
        前向传播：统一多模态位置编码
        
        Args:
            text_pos_1d: 1D文本位置编码 (batch, text_len, 2)
            vision_pos_2d: 2D视觉位置编码 (batch, patch_num, 4)
            
        Returns:
            (unified_text_pos, unified_vision_pos): 统一的位置编码
        """
        unified_text_pos = None
        unified_vision_pos = None
        
        if text_pos_1d is not None:
            unified_text_pos = self.embed_1d_to_unified(text_pos_1d)
            
        if vision_pos_2d is not None:
            unified_vision_pos = self.embed_2d_to_unified(vision_pos_2d)
        
        # 记录统计信息
        if self.config.log_statistics:
            logger.debug(f"嵌入统计: {self.get_embedding_stats()}")
        
        return unified_text_pos, unified_vision_pos
    
    def get_embedding_stats(self) -> Dict[str, Any]:
        """获取嵌入统计信息"""
        stats = self.stats.copy()
        stats.update({
            'target_dim': self.config.target_dim,
            'minkowski_metric_norm': self.minkowski_metric.norm().item(),
            'embed_1d_weight_norm': self.embed_1d_linear.weight.norm().item(),
        })
        
        if hasattr(self.embed_2d_linear, 'weight'):
            stats['embed_2d_weight_norm'] = self.embed_2d_linear.weight.norm().item()
        
        return stats
    
    def reset_stats(self):
        """重置统计信息"""
        self.stats = {key: 0 for key in self.stats.keys()}


def create_unified_minkowski_embedding(d_model: int = 768, 
                                     target_dim: int = 4,
                                     enable_verification: bool = True) -> UnifiedMinkowskiEmbedding:
    """创建统一Minkowski嵌入层的便捷函数"""
    config = UnifiedMinkowskiConfig(
        target_dim=target_dim,
        d_model=d_model,
        enable_verification=enable_verification
    )
    return UnifiedMinkowskiEmbedding(config)


# 导出接口
__all__ = [
    'UnifiedMinkowskiEmbedding',
    'UnifiedMinkowskiConfig',
    'MetricVerificationError',
    'create_unified_minkowski_embedding'
]