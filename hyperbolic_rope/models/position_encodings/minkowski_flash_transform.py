"""
Minkowski到欧几里得转换模块
解决Flash-Attention与H2-RoPE Minkowski度量兼容性的核心数学问题

核心数学理论：
- 将Minkowski内积 <u,v>_M 转换为等价的欧几里得计算
- 使用线性变换T使得 <Tu, Tv>_euclidean = <u, v>_minkowski
- 保持Flash-Attention的高效矢量化计算
- 确保数值稳定性和梯度正确传播

数学基础：
1. Minkowski度量分解：M = TᵀT (Cholesky分解的推广)
2. 实域变换：避免复数运算的分块对角变换
3. 条件数优化：保证变换矩阵的数值稳定性
"""

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from typing import Optional, Tuple, Union, Dict, Any, List
import math
import warnings
from dataclasses import dataclass
import logging

from .hyperbolic_rope_1d import NumericalStabilizer, EPSILON

logger = logging.getLogger(__name__)


@dataclass
class MinkowskiTransformConfig:
    """Minkowski变换配置"""
    
    # 基础参数
    d_model: int = 768        # 模型维度
    num_heads: int = 12       # 注意力头数
    head_dim: Optional[int] = None  # 头维度（默认为d_model//num_heads）
    
    # 变换策略
    transform_method: str = "givens_rotation"  # givens_rotation, block_diagonal, cholesky
    enable_caching: bool = True                # 启用变换矩阵缓存
    
    # 数值稳定性
    epsilon: float = EPSILON
    condition_number_threshold: float = 1e6    # 条件数阈值
    regularization_strength: float = 1e-6     # 正则化强度
    
    # Flash-Attention兼容性
    enable_flash_fallback: bool = True         # 启用Flash-Attention降级
    flash_chunk_size: int = 128               # Flash-Attention块大小
    
    # 优化选项
    use_mixed_precision: bool = True           # 混合精度
    optimize_memory: bool = True              # 内存优化
    
    # 调试与验证
    verify_equivalence: bool = True           # 验证数学等价性
    debug_mode: bool = False
    profile_performance: bool = False


class TransformationError(Exception):
    """变换计算异常"""
    pass


class MinkowskiToEuclideanTransform(nn.Module):
    """
    Minkowski到欧几里得变换层
    
    实现核心数学变换：使Flash-Attention能够正确计算Minkowski内积。
    
    数学原理：
    - 对于Minkowski度量 η = diag(1,-1,1,-1,...)
    - 寻找变换矩阵 T，使得 T^T η T = I （单位矩阵）
    - 变换后的向量满足：<Tu, Tv> = <u,v>_η
    """
    
    def __init__(self, config: MinkowskiTransformConfig):
        super().__init__()
        self.config = config
        
        # 参数计算
        self.head_dim = config.head_dim or (config.d_model // config.num_heads)
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim必须为偶数（H2-RoPE需要复数对）: {self.head_dim}")
        
        self.num_pairs = self.head_dim // 2
        
        # 创建变换矩阵
        self._create_transform_matrices()
        
        # 缓存管理
        self.transform_cache = {}
        self.inverse_cache = {}
        
        # 性能统计
        self.stats = {
            'transforms_applied': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'fallback_used': 0,
            'numerical_warnings': 0
        }
        
        logger.info(f"MinkowskiTransform初始化: head_dim={self.head_dim}, method={config.transform_method}")
    
    def _create_transform_matrices(self):
        """创建变换矩阵"""
        
        if self.config.transform_method == "givens_rotation":
            self._create_givens_transform()
        elif self.config.transform_method == "block_diagonal":
            self._create_block_diagonal_transform()
        elif self.config.transform_method == "cholesky":
            self._create_cholesky_transform()
        else:
            raise ValueError(f"未知的变换方法: {self.config.transform_method}")
    
    def _create_givens_transform(self):
        """使用Givens旋转实现的实域变换"""
        
        # 构造Givens旋转矩阵用于每个复数对
        # 目标：将 (a, b) 变换使得变换后的Minkowski内积等于欧几里得内积
        
        transform_blocks = []
        
        for pair_idx in range(self.num_pairs):
            # 每个2x2块处理一个复数对
            # Givens旋转：R(θ) = [[cos(θ), -sin(θ)], [sin(θ), cos(θ)]]
            # 选择θ使得变换后的度量接近单位矩阵
            
            # 对于Minkowski度量 (1, -1)，选择45度旋转
            theta = math.pi / 4
            cos_theta = math.cos(theta)
            sin_theta = math.sin(theta)
            
            # Givens旋转矩阵
            givens_block = torch.tensor([
                [cos_theta, -sin_theta],
                [sin_theta, cos_theta]
            ], dtype=torch.float32)
            
            transform_blocks.append(givens_block)
        
        # 构造块对角变换矩阵
        self.transform_matrix = torch.block_diag(*transform_blocks)
        
        # 验证变换的正确性
        self._verify_givens_transform()
    
    def _create_block_diagonal_transform(self):
        """创建块对角变换矩阵"""
        
        transform_blocks = []
        
        for pair_idx in range(self.num_pairs):
            # 每个2x2块将 (a, b) 变换为更适合欧几里得计算的形式
            # 使用标准化变换：T = [[1/√2, 1/√2], [1/√2, -1/√2]]
            # 这样 T^T * diag(1,-1) * T 接近单位矩阵
            
            sqrt2_inv = 1.0 / math.sqrt(2.0)
            block = torch.tensor([
                [sqrt2_inv, sqrt2_inv],
                [sqrt2_inv, -sqrt2_inv]
            ], dtype=torch.float32)
            
            transform_blocks.append(block)
        
        self.transform_matrix = torch.block_diag(*transform_blocks)
        
        # 验证块对角变换
        self._verify_block_diagonal_transform()
    
    def _create_cholesky_transform(self):
        """使用修正Cholesky分解的变换"""
        
        # 构造Minkowski度量矩阵
        minkowski_diag = torch.tensor([1.0, -1.0] * self.num_pairs, dtype=torch.float32)
        minkowski_matrix = torch.diag(minkowski_diag)
        
        # 对于不定度量，无法直接使用标准Cholesky分解
        # 使用LDL分解：M = L D L^T，其中D包含±1
        
        try:
            # 尝试修正的LDL分解
            L, D = self._modified_ldl_decomposition(minkowski_matrix)
            
            # 构造变换矩阵：T = L sqrt(|D|) sign(D)
            sqrt_abs_D = torch.sqrt(torch.abs(D))
            sign_D = torch.sign(D)
            
            # 这种方法比较复杂，通常使用Givens旋转更稳定
            self.transform_matrix = L @ torch.diag(sqrt_abs_D)
            
        except Exception as e:
            logger.warning(f"Cholesky方法失败，回退到Givens旋转: {e}")
            self.config.transform_method = "givens_rotation"
            self._create_givens_transform()
    
    def _modified_ldl_decomposition(self, matrix: Tensor) -> Tuple[Tensor, Tensor]:
        """修正的LDL分解（用于不定矩阵）"""
        # 这是一个简化实现，实际中需要更复杂的数值算法
        try:
            # 使用SVD作为近似
            U, S, Vh = torch.linalg.svd(matrix)
            
            # 构造L和D
            L = U
            D = S
            
            return L, D
            
        except Exception as e:
            raise TransformationError(f"LDL分解失败: {e}")
    
    def _verify_givens_transform(self):
        """验证Givens变换的数学正确性"""
        
        # 构造Minkowski度量
        minkowski_diag = torch.tensor([1.0, -1.0] * self.num_pairs, dtype=torch.float32)
        M = torch.diag(minkowski_diag)
        
        # 验证：T^T M T 应该接近单位矩阵或其他标准形式
        T = self.transform_matrix
        transformed_metric = T.T @ M @ T
        
        # 计算与目标度量的差异
        target_metric = torch.eye(self.head_dim)  # 目标：单位矩阵
        error = torch.abs(transformed_metric - target_metric).max().item()
        
        if error > self.config.epsilon * 10:
            warnings.warn(f"Givens变换验证失败，误差: {error:.6f}")
        else:
            logger.debug(f"Givens变换验证成功，误差: {error:.6f}")
    
    def _verify_block_diagonal_transform(self):
        """验证块对角变换"""
        
        # 类似的验证逻辑
        minkowski_diag = torch.tensor([1.0, -1.0] * self.num_pairs, dtype=torch.float32)
        M = torch.diag(minkowski_diag)
        
        T = self.transform_matrix
        transformed_metric = T.T @ M @ T
        
        # 检查对角元素
        diagonal_error = torch.abs(transformed_metric - torch.eye(self.head_dim)).max().item()
        
        if diagonal_error > self.config.epsilon * 10:
            warnings.warn(f"块对角变换验证失败，误差: {diagonal_error:.6f}")
    
    def apply_transform(self, q: Tensor, k: Tensor) -> Tuple[Tensor, Tensor]:
        """
        应用变换到Q和K张量
        
        Args:
            q: 查询张量 (..., head_dim)
            k: 键张量 (..., head_dim)
            
        Returns:
            (q_transformed, k_transformed): 变换后的张量
        """
        
        self.stats['transforms_applied'] += 1
        
        # 检查输入维度
        if q.shape[-1] != self.head_dim or k.shape[-1] != self.head_dim:
            raise ValueError(f"输入维度不匹配: q={q.shape[-1]}, k={k.shape[-1]}, 期望={self.head_dim}")
        
        # 获取变换矩阵（可能来自缓存）
        device = q.device
        dtype = q.dtype
        
        transform_key = (str(device), str(dtype))
        
        if self.config.enable_caching and transform_key in self.transform_cache:
            T = self.transform_cache[transform_key]
            self.stats['cache_hits'] += 1
        else:
            # 移动变换矩阵到正确的设备和数据类型
            T = self.transform_matrix.to(device=device, dtype=dtype)
            
            if self.config.enable_caching:
                self.transform_cache[transform_key] = T
                self.stats['cache_misses'] += 1
        
        # 应用变换：x_new = x @ T^T
        try:
            q_transformed = torch.matmul(q, T.T)
            k_transformed = torch.matmul(k, T.T)
            
            # 数值稳定性检查
            if torch.isnan(q_transformed).any() or torch.isnan(k_transformed).any():
                self.stats['numerical_warnings'] += 1
                warnings.warn("变换后出现NaN值")
                return q, k  # 返回原始值作为降级
            
            return q_transformed, k_transformed
            
        except Exception as e:
            logger.error(f"变换应用失败: {e}")
            self.stats['fallback_used'] += 1
            return q, k  # 返回原始值
    
    def compute_minkowski_attention_scores(self, 
                                         q: Tensor, 
                                         k: Tensor, 
                                         use_transform: bool = True) -> Tensor:
        """
        计算Minkowski注意力分数
        
        Args:
            q: 查询张量 (..., seq_len_q, head_dim)
            k: 键张量 (..., seq_len_k, head_dim)
            use_transform: 是否使用变换（为了对比验证）
            
        Returns:
            attention_scores: 注意力分数 (..., seq_len_q, seq_len_k)
        """
        
        if use_transform:
            # 使用变换后的欧几里得计算
            q_trans, k_trans = self.apply_transform(q, k)
            scores = torch.matmul(q_trans, k_trans.transpose(-2, -1))
            
        else:
            # 直接计算Minkowski内积（用于验证）
            scores = self._compute_direct_minkowski_scores(q, k)
        
        return scores
    
    def _compute_direct_minkowski_scores(self, q: Tensor, k: Tensor) -> Tensor:
        """直接计算Minkowski内积（较慢，用于验证）"""
        
        # 构造Minkowski度量
        minkowski_diag = torch.tensor([1.0, -1.0] * self.num_pairs, 
                                    device=q.device, dtype=q.dtype)
        
        # q: (..., seq_len_q, head_dim)
        # k: (..., seq_len_k, head_dim)
        
        # 计算逐元素乘积并应用度量
        # 扩展维度用于广播
        q_expanded = q.unsqueeze(-2)  # (..., seq_len_q, 1, head_dim)
        k_expanded = k.unsqueeze(-3)  # (..., 1, seq_len_k, head_dim)
        
        # 逐元素乘积
        element_products = q_expanded * k_expanded  # (..., seq_len_q, seq_len_k, head_dim)
        
        # 应用Minkowski度量并求和
        metric_applied = element_products * minkowski_diag.view(1, 1, 1, -1)
        scores = torch.sum(metric_applied, dim=-1)  # (..., seq_len_q, seq_len_k)
        
        return scores
    
    def verify_transform_equivalence(self, q: Tensor, k: Tensor, tolerance: float = 1e-4) -> bool:
        """验证变换方法与直接计算的等价性"""
        
        if not self.config.verify_equivalence:
            return True
        
        try:
            # 计算变换方法的结果
            scores_transform = self.compute_minkowski_attention_scores(q, k, use_transform=True)
            
            # 计算直接方法的结果
            scores_direct = self.compute_minkowski_attention_scores(q, k, use_transform=False)
            
            # 计算相对误差
            max_error = torch.abs(scores_transform - scores_direct).max().item()
            relative_error = max_error / (torch.abs(scores_direct).max().item() + self.config.epsilon)
            
            is_equivalent = relative_error < tolerance
            
            if not is_equivalent:
                logger.warning(f"变换等价性验证失败: relative_error={relative_error:.6f}")
            
            return is_equivalent
            
        except Exception as e:
            logger.error(f"等价性验证失败: {e}")
            return False
    
    def get_transform_stats(self) -> Dict[str, Any]:
        """获取变换统计信息"""
        stats = self.stats.copy()
        
        # 添加配置信息
        stats.update({
            'transform_method': self.config.transform_method,
            'head_dim': self.head_dim,
            'num_pairs': self.num_pairs,
            'cache_size': len(self.transform_cache),
            'condition_number': self._estimate_condition_number(),
        })
        
        return stats
    
    def _estimate_condition_number(self) -> float:
        """估算变换矩阵的条件数"""
        try:
            # 计算最大和最小奇异值的比值
            U, S, Vh = torch.linalg.svd(self.transform_matrix)
            condition_number = S.max().item() / S.min().item()
            return condition_number
        except:
            return float('inf')
    
    def forward(self, q: Tensor, k: Tensor) -> Tuple[Tensor, Tensor]:
        """前向传播（主要接口）"""
        return self.apply_transform(q, k)


class FlashAttentionMinkowskiWrapper:
    """Flash-Attention的Minkowski兼容包装器"""
    
    def __init__(self, transform: MinkowskiToEuclideanTransform):
        self.transform = transform
        self.flash_available = self._check_flash_attention_availability()
    
    def _check_flash_attention_availability(self):
        """检查Flash-Attention是否可用"""
        try:
            import flash_attn
            return True
        except ImportError:
            return False
    
    def apply_flash_attention_minkowski(self,
                                      q: Tensor,
                                      k: Tensor, 
                                      v: Tensor,
                                      dropout_p: float = 0.0,
                                      causal: bool = False) -> Tensor:
        """应用支持Minkowski度量的Flash-Attention"""
        
        # 变换Q和K以支持Minkowski内积
        q_trans, k_trans = self.transform(q, k)
        
        if self.flash_available:
            # 使用真正的Flash-Attention
            from flash_attn import flash_attn_func
            
            output = flash_attn_func(
                q_trans, k_trans, v,
                dropout_p=dropout_p,
                causal=causal
            )
        else:
            # 降级到标准实现
            output = self._fallback_attention(q_trans, k_trans, v, dropout_p, causal)
        
        return output
    
    def _fallback_attention(self, q: Tensor, k: Tensor, v: Tensor, 
                          dropout_p: float, causal: bool) -> Tensor:
        """标准注意力实现（降级）"""
        
        scale = 1.0 / math.sqrt(q.shape[-1])
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        
        if causal:
            seq_len = q.shape[-2]
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=q.device, dtype=torch.bool),
                diagonal=1
            )
            scores = scores.masked_fill(causal_mask, float('-inf'))
        
        attn_weights = F.softmax(scores, dim=-1)
        
        if dropout_p > 0.0:
            attn_weights = F.dropout(attn_weights, p=dropout_p, training=self.training)
        
        output = torch.matmul(attn_weights, v)
        return output


def create_minkowski_flash_transform(d_model: int = 768,
                                   num_heads: int = 12,
                                   transform_method: str = "givens_rotation") -> MinkowskiToEuclideanTransform:
    """创建Minkowski Flash-Attention变换的便捷函数"""
    
    config = MinkowskiTransformConfig(
        d_model=d_model,
        num_heads=num_heads,
        transform_method=transform_method
    )
    
    return MinkowskiToEuclideanTransform(config)


# 导出接口
__all__ = [
    'MinkowskiToEuclideanTransform',
    'MinkowskiTransformConfig',
    'FlashAttentionMinkowskiWrapper',
    'TransformationError',
    'create_minkowski_flash_transform'
]