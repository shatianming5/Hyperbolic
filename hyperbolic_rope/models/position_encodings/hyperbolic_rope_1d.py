"""
1D Hyperbolic RoPE (H1D-RoPE)

1D文本序列的超曲位置编码实现，基于Lorentz boost和Minkowski度量。
核心数学理论：
- 使用双曲函数cosh/sinh替代RoPE的cos/sin
- Lorentz boost变换：B(α) = [[cosh α, sinh α], [sinh α, cosh α]]
- Minkowski度量：通过对K的奇数维乘-1实现
- 频谱设计：φ_k = φ_min * r^k，与RoPE同形但整体更小
"""

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from typing import Optional, Tuple, Union, Dict, Any
import math
import warnings
from dataclasses import dataclass, field

# 数值稳定性常量
EPSILON = 1e-6
MAX_ALPHA = 10.0
MIN_PHI = 1e-6


@dataclass
class H1DRoPEConfig:
    """H1D-RoPE配置类"""
    
    # 基础参数
    d_model: int = 768  # 模型维度
    max_seq_len: int = 2048  # 最大序列长度
    
    # 频谱参数（核心）
    phi_min: float = 1e-4  # 最小频率（比RoPE小5-10倍）
    freq_ratio: float = 1.3  # 频率比例 r（几何级数）
    learnable_freq: bool = True  # 是否可学习频率
    
    # 双曲参数
    alpha_max: float = 8.0  # 最大双曲参数
    alpha_compression: str = "tanh"  # 压缩函数：tanh, clip, sigmoid
    
    # 数值稳定性
    epsilon: float = EPSILON
    gradient_clipping: float = 1.0
    use_cache: bool = True  # 使用预计算缓存
    
    # 高级选项
    per_head_freq: bool = False  # 每个注意力头独立频率
    causal_mask: bool = True  # 因果掩码支持
    
    # 调试模式
    debug_mode: bool = False
    monitor_numerical_stability: bool = True


class NumericalStabilizer:
    """数值稳定性工具类"""
    
    @staticmethod
    def compress_alpha(alpha: Tensor, alpha_max: float, method: str = "tanh") -> Tensor:
        """压缩α值避免数值溢出"""
        if method == "tanh":
            return alpha_max * torch.tanh(alpha / alpha_max)
        elif method == "clip":
            return torch.clamp(alpha, -alpha_max, alpha_max)
        elif method == "sigmoid":
            return alpha_max * (2 * torch.sigmoid(alpha / alpha_max) - 1)
        else:
            raise ValueError(f"未知的压缩方法: {method}")
    
    @staticmethod
    def safe_cosh_sinh(alpha: Tensor, epsilon: float = EPSILON) -> Tuple[Tensor, Tensor]:
        """数值稳定的cosh/sinh计算"""
        # 对于大值使用指数的稳定形式
        abs_alpha = torch.abs(alpha)
        
        # 使用条件计算避免溢出
        mask_large = abs_alpha > 20.0  # exp(20) ≈ 5×10^8，接近float32极限
        mask_small = abs_alpha < epsilon
        
        # 小值情况：使用泰勒展开
        cosh_small = 1.0 + 0.5 * alpha * alpha
        sinh_small = alpha * (1.0 + alpha * alpha / 6.0)
        
        # 大值情况：使用稳定公式
        exp_alpha = torch.exp(alpha)
        exp_neg_alpha = torch.exp(-alpha)
        cosh_large = 0.5 * (exp_alpha + exp_neg_alpha)
        sinh_large = 0.5 * (exp_alpha - exp_neg_alpha)
        
        # 正常情况
        cosh_normal = torch.cosh(alpha)
        sinh_normal = torch.sinh(alpha)
        
        # 分段计算
        cosh = torch.where(mask_small, cosh_small,
                          torch.where(mask_large, cosh_large, cosh_normal))
        sinh = torch.where(mask_small, sinh_small,
                          torch.where(mask_large, sinh_large, sinh_normal))
        
        return cosh, sinh
    
    @staticmethod
    def check_numerical_health(tensor: Tensor, name: str = "tensor") -> Dict[str, Any]:
        """检查张量的数值健康状况"""
        stats = {
            f"{name}_has_nan": torch.isnan(tensor).any().item(),
            f"{name}_has_inf": torch.isinf(tensor).any().item(), 
            f"{name}_min": tensor.min().item(),
            f"{name}_max": tensor.max().item(),
            f"{name}_mean": tensor.mean().item(),
            f"{name}_std": tensor.std().item()
        }
        
        # 警告检查
        if stats[f"{name}_has_nan"] or stats[f"{name}_has_inf"]:
            warnings.warn(f"{name}包含NaN或Inf值！")
        
        return stats


class H1DRoPECache:
    """H1D-RoPE预计算缓存"""
    
    def __init__(self, config: H1DRoPEConfig):
        self.config = config
        self.cache = {}
    
    def get_cached_values(self, 
                         seq_len: int, 
                         device: torch.device, 
                         dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        """获取缓存的cosh/sinh值"""
        cache_key = (seq_len, device, dtype)
        
        if cache_key not in self.cache:
            self._precompute_cache(seq_len, device, dtype)
        
        return self.cache[cache_key]
    
    def _precompute_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        """预计算cosh/sinh缓存"""
        # 生成频率序列
        d_pairs = self.config.d_model // 2
        freqs = self._generate_frequencies(d_pairs, device, dtype)
        
        # 生成位置序列
        positions = torch.arange(seq_len, device=device, dtype=dtype)
        
        # 计算所有位置-频率组合的α值
        # shape: (seq_len, d_pairs)
        alphas = positions.unsqueeze(1) * freqs.unsqueeze(0)
        
        # 应用压缩
        alphas = NumericalStabilizer.compress_alpha(
            alphas, 
            self.config.alpha_max, 
            self.config.alpha_compression
        )
        
        # 计算cosh/sinh
        cosh_vals, sinh_vals = NumericalStabilizer.safe_cosh_sinh(alphas, self.config.epsilon)
        
        cache_key = (seq_len, device, dtype)
        self.cache[cache_key] = (cosh_vals, sinh_vals)
    
    def _generate_frequencies(self, d_pairs: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        """生成频率序列"""
        k_indices = torch.arange(d_pairs, device=device, dtype=dtype)
        freqs = self.config.phi_min * (self.config.freq_ratio ** k_indices)
        return freqs


class H1DRoPE(nn.Module):
    """
    1D Hyperbolic RoPE核心实现
    
    基于Lorentz boost的1D超曲位置编码：
    1. 将d_model按对分组为二维向量
    2. 对每组应用双曲boost：B(α) = [[cosh α, sinh α], [sinh α, cosh α]]
    3. 使用Minkowski度量：通过对K奇数维乘-1实现
    4. 保持与RoPE相同的复杂度O(d)
    """
    
    def __init__(self, config: H1DRoPEConfig):
        super().__init__()
        self.config = config
        
        # 维度检查
        if config.d_model % 2 != 0:
            raise ValueError(f"d_model={config.d_model}必须是偶数（二维分组）")
        
        self.d_pairs = config.d_model // 2
        
        # 频率参数（可学习或固定）
        if config.learnable_freq:
            self.freq_params = nn.Parameter(self._init_frequencies())
        else:
            self.register_buffer('freq_params', self._init_frequencies())
        
        # 数值稳定器
        self.stabilizer = NumericalStabilizer()
        
        # 预计算缓存
        if config.use_cache:
            self.cache = H1DRoPECache(config)
        else:
            self.cache = None
        
        # 调试统计
        if config.debug_mode:
            self.debug_stats = {}
        
    def _init_frequencies(self) -> Tensor:
        """初始化频率参数"""
        k_indices = torch.arange(self.d_pairs, dtype=torch.float32)
        freqs = self.config.phi_min * (self.config.freq_ratio ** k_indices)
        
        # 确保频率在合理范围内
        freqs = torch.clamp(freqs, MIN_PHI, self.config.phi_min * 100)
        
        return freqs
    
    def _compute_alphas(self, positions: Tensor) -> Tensor:
        """计算双曲参数α"""
        # positions: (batch_size, seq_len) 或 (seq_len,)
        # 输出: (batch_size, seq_len, d_pairs) 或 (seq_len, d_pairs)
        
        if positions.dim() == 1:
            # shape: (seq_len, d_pairs)
            alphas = positions.unsqueeze(1) * self.freq_params.unsqueeze(0)
        else:
            # shape: (batch_size, seq_len, d_pairs)
            alphas = positions.unsqueeze(2) * self.freq_params.unsqueeze(0).unsqueeze(0)
        
        # 应用数值稳定性压缩
        alphas = self.stabilizer.compress_alpha(
            alphas, 
            self.config.alpha_max,
            self.config.alpha_compression
        )
        
        return alphas
    
    def _apply_lorentz_boost(self, 
                           x: Tensor, 
                           alphas: Tensor, 
                           apply_minkowski: bool = False) -> Tensor:
        """
        应用Lorentz boost变换
        
        Args:
            x: 输入张量，shape: (..., d_model)
            alphas: 双曲参数，shape: (..., d_pairs)
            apply_minkowski: 是否应用Minkowski度量（对K使用）
        
        Returns:
            变换后的张量，shape: (..., d_model)
        """
        # 重塑为二维对
        original_shape = x.shape
        x_pairs = x.view(*original_shape[:-1], self.d_pairs, 2)
        
        # 计算cosh/sinh
        cosh_vals, sinh_vals = self.stabilizer.safe_cosh_sinh(alphas, self.config.epsilon)
        
        # 添加最后一维以匹配x_pairs
        cosh_vals = cosh_vals.unsqueeze(-1)  # (..., d_pairs, 1)
        sinh_vals = sinh_vals.unsqueeze(-1)  # (..., d_pairs, 1)
        
        # Lorentz boost变换：
        # x1' = cosh(α) * x1 + sinh(α) * x2
        # x2' = sinh(α) * x1 + cosh(α) * x2
        x1, x2 = x_pairs[..., 0:1], x_pairs[..., 1:2]
        
        x1_new = cosh_vals * x1 + sinh_vals * x2
        x2_new = sinh_vals * x1 + cosh_vals * x2
        
        # 重新组合
        x_new = torch.cat([x1_new, x2_new], dim=-1)
        
        # 应用Minkowski度量（对K的奇数维乘-1）
        if apply_minkowski:
            minkowski_sign = torch.tensor([1.0, -1.0], device=x.device, dtype=x.dtype)
            minkowski_sign = minkowski_sign.repeat(self.d_pairs)
            x_new = x_new * minkowski_sign
        
        # 恢复原始形状
        x_new = x_new.view(original_shape)
        
        return x_new
    
    def forward(self, 
                q: Tensor, 
                k: Tensor, 
                positions: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """
        前向传播
        
        Args:
            q: 查询张量，shape: (batch_size, seq_len, d_model)
            k: 键张量，shape: (batch_size, seq_len, d_model)
            positions: 位置索引，shape: (seq_len,) 或 (batch_size, seq_len)
        
        Returns:
            变换后的(q, k)元组
        """
        batch_size, seq_len, d_model = q.shape
        
        # 生成位置索引（如果未提供）
        if positions is None:
            positions = torch.arange(seq_len, device=q.device, dtype=q.dtype)
        
        # 计算双曲参数
        alphas = self._compute_alphas(positions)
        
        # 应用Lorentz boost
        q_rotated = self._apply_lorentz_boost(q, alphas, apply_minkowski=False)
        k_rotated = self._apply_lorentz_boost(k, alphas, apply_minkowski=True)  # K应用Minkowski
        
        # 数值健康检查（调试模式）
        if self.config.debug_mode and self.config.monitor_numerical_stability:
            self.debug_stats.update(self.stabilizer.check_numerical_health(q_rotated, "q_rotated"))
            self.debug_stats.update(self.stabilizer.check_numerical_health(k_rotated, "k_rotated"))
            self.debug_stats.update(self.stabilizer.check_numerical_health(alphas, "alphas"))
        
        return q_rotated, k_rotated
    
    def get_relative_attention_bias(self, 
                                  q_pos: Tensor, 
                                  k_pos: Tensor) -> Tensor:
        """
        计算相对注意力偏置（用于验证相对不变性）
        
        Args:
            q_pos: Q位置，shape: (q_len,)
            k_pos: K位置，shape: (k_len,)
        
        Returns:
            相对偏置，shape: (q_len, k_len)
        """
        # 计算相对位移
        relative_pos = q_pos.unsqueeze(1) - k_pos.unsqueeze(0)  # (q_len, k_len)
        
        # 计算相对α值
        alphas = self._compute_alphas(relative_pos)  # (q_len, k_len, d_pairs)
        
        # 计算cosh值作为相对偏置的基础
        cosh_vals, _ = self.stabilizer.safe_cosh_sinh(alphas, self.config.epsilon)
        
        # 简单求和作为标量偏置
        bias = cosh_vals.sum(dim=-1)  # (q_len, k_len)
        
        return bias
    
    def extra_repr(self) -> str:
        """模块字符串表示"""
        return (f'd_model={self.config.d_model}, '
                f'max_seq_len={self.config.max_seq_len}, '
                f'phi_min={self.config.phi_min:.2e}, '
                f'freq_ratio={self.config.freq_ratio}, '
                f'alpha_max={self.config.alpha_max}, '
                f'learnable_freq={self.config.learnable_freq}')