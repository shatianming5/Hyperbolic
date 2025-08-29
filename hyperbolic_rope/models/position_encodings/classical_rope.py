"""
Classical RoPE基线实现

标准的旋转位置编码（Rotary Positional Embedding）实现，用作H2-RoPE的基线对比。
包括：
- 1D RoPE（文本序列）
- 2D RoPE（视觉补丁）
- 支持NTK/YaRN等扩展方法
"""

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from typing import Optional, Tuple, Union, Dict, Any
import math
import warnings
from dataclasses import dataclass, field
from enum import Enum


class ExtensionMethod(Enum):
    """上下文扩展方法"""
    NONE = "none"           # 标准RoPE
    NTK = "ntk"             # NTK-aware扩展
    YARN = "yarn"           # YaRN扩展
    ALIBI = "alibi"         # ALiBi风格线性偏置


@dataclass
class ClassicalRoPEConfig:
    """Classical RoPE配置"""
    
    # 基础参数
    d_model: int = 768
    max_seq_len: int = 2048
    base_frequency: float = 10000.0
    
    # 扩展方法
    extension_method: ExtensionMethod = ExtensionMethod.NONE
    extension_factor: float = 4.0  # 扩展倍数
    
    # YaRN特定参数
    yarn_attention_factor: float = 0.1
    yarn_beta_fast: int = 32
    yarn_beta_slow: int = 1
    
    # 数值选项
    use_cache: bool = True
    dtype: torch.dtype = torch.float32


@dataclass 
class ClassicalRoPE2DConfig:
    """Classical 2D RoPE配置"""
    
    # 基础参数
    d_model: int = 768
    max_height: int = 224
    max_width: int = 224
    base_frequency: float = 10000.0
    
    # 坐标系
    normalize_coordinates: bool = True  # 归一化坐标到[0,1]
    
    # 数值选项
    use_cache: bool = True
    dtype: torch.dtype = torch.float32


class ClassicalRoPECache:
    """Classical RoPE缓存"""
    
    def __init__(self, config: ClassicalRoPEConfig):
        self.config = config
        self.cache = {}
    
    def get_cached_values(self,
                         seq_len: int,
                         device: torch.device,
                         dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        """获取缓存的cos/sin值"""
        cache_key = (seq_len, device, dtype)
        
        if cache_key not in self.cache:
            self._precompute_cache(seq_len, device, dtype)
        
        return self.cache[cache_key]
    
    def _precompute_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        """预计算cos/sin缓存"""
        d_pairs = self.config.d_model // 2
        
        # 生成频率序列
        k_indices = torch.arange(d_pairs, device=device, dtype=dtype)
        freqs = 1.0 / (self.config.base_frequency ** (k_indices * 2.0 / self.config.d_model))
        
        # 应用扩展方法
        if self.config.extension_method == ExtensionMethod.NTK:
            # NTK-aware扩展
            alpha = self.config.extension_factor
            base = self.config.base_frequency * alpha ** (self.config.d_model / (self.config.d_model - 2))
            freqs = 1.0 / (base ** (k_indices * 2.0 / self.config.d_model))
        
        elif self.config.extension_method == ExtensionMethod.YARN:
            # YaRN扩展（简化版本）
            scale_factor = max(1, seq_len / self.config.max_seq_len)
            freqs = freqs / scale_factor
        
        # 生成位置序列
        positions = torch.arange(seq_len, device=device, dtype=dtype)
        
        # 计算角度
        angles = positions.unsqueeze(1) * freqs.unsqueeze(0)  # (seq_len, d_pairs)
        
        # 计算cos/sin
        cos_vals = torch.cos(angles)
        sin_vals = torch.sin(angles)
        
        cache_key = (seq_len, device, dtype)
        self.cache[cache_key] = (cos_vals, sin_vals)


class ClassicalRoPE(nn.Module):
    """
    Classical RoPE实现
    
    标准的旋转位置编码，每个二维对应用旋转矩阵：
    R(θ) = [[cos θ, -sin θ], [sin θ, cos θ]]
    """
    
    def __init__(self, config: ClassicalRoPEConfig):
        super().__init__()
        self.config = config
        
        if config.d_model % 2 != 0:
            raise ValueError(f"d_model={config.d_model}必须是偶数")
        
        self.d_pairs = config.d_model // 2
        
        # 预计算缓存
        if config.use_cache:
            self.cache = ClassicalRoPECache(config)
        else:
            self.cache = None
    
    def _compute_angles(self, positions: Tensor) -> Tensor:
        """计算旋转角度"""
        device, dtype = positions.device, positions.dtype
        
        # 生成频率
        k_indices = torch.arange(self.d_pairs, device=device, dtype=dtype)
        freqs = 1.0 / (self.config.base_frequency ** (k_indices * 2.0 / self.config.d_model))
        
        # 计算角度
        if positions.dim() == 1:
            angles = positions.unsqueeze(1) * freqs.unsqueeze(0)
        else:
            angles = positions.unsqueeze(2) * freqs.unsqueeze(0).unsqueeze(0)
        
        return angles
    
    def _apply_rotation(self, x: Tensor, angles: Tensor) -> Tensor:
        """应用旋转变换"""
        # 重塑为二维对
        original_shape = x.shape
        x_pairs = x.view(*original_shape[:-1], self.d_pairs, 2)
        
        # 计算cos/sin
        cos_vals = torch.cos(angles).unsqueeze(-1)
        sin_vals = torch.sin(angles).unsqueeze(-1)
        
        # 旋转变换
        x1, x2 = x_pairs[..., 0:1], x_pairs[..., 1:2]
        x1_new = cos_vals * x1 - sin_vals * x2
        x2_new = sin_vals * x1 + cos_vals * x2
        
        # 重新组合
        x_new = torch.cat([x1_new, x2_new], dim=-1)
        
        return x_new.view(original_shape)
    
    def forward(self, 
                q: Tensor,
                k: Tensor,
                positions: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """前向传播"""
        batch_size, seq_len, d_model = q.shape
        
        # 生成位置索引
        if positions is None:
            positions = torch.arange(seq_len, device=q.device, dtype=q.dtype)
        
        # 计算角度
        angles = self._compute_angles(positions)
        
        # 应用旋转
        q_rotated = self._apply_rotation(q, angles)
        k_rotated = self._apply_rotation(k, angles)
        
        return q_rotated, k_rotated


class ClassicalRoPE2D(nn.Module):
    """
    Classical 2D RoPE实现
    
    2D旋转位置编码，适用于视觉任务：
    - 每个patch有(x,y)坐标
    - 频率分配给x和y维度
    """
    
    def __init__(self, config: ClassicalRoPE2DConfig):
        super().__init__()
        self.config = config
        
        if config.d_model % 4 != 0:
            raise ValueError(f"2D RoPE要求d_model能被4整除，当前: {config.d_model}")
        
        self.d_pairs = config.d_model // 2
        self.d_pairs_per_dim = self.d_pairs // 2  # x和y各一半
    
    def _compute_2d_angles(self,
                          height: int,
                          width: int,
                          device: torch.device,
                          dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        """计算2D角度"""
        # 生成频率
        k_indices = torch.arange(self.d_pairs_per_dim, device=device, dtype=dtype)
        freqs = 1.0 / (self.config.base_frequency ** (k_indices * 4.0 / self.config.d_model))
        
        # 生成坐标网格
        if self.config.normalize_coordinates:
            y_coords = torch.linspace(0, 1, height, device=device, dtype=dtype)
            x_coords = torch.linspace(0, 1, width, device=device, dtype=dtype)
        else:
            y_coords = torch.arange(height, device=device, dtype=dtype)
            x_coords = torch.arange(width, device=device, dtype=dtype)
        
        coords_y, coords_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
        
        # 计算角度
        angles_x = coords_x.unsqueeze(2) * freqs.unsqueeze(0).unsqueeze(0)  # (H, W, d_pairs_per_dim)
        angles_y = coords_y.unsqueeze(2) * freqs.unsqueeze(0).unsqueeze(0)  # (H, W, d_pairs_per_dim)
        
        return angles_x, angles_y
    
    def _apply_2d_rotation(self,
                          x: Tensor,
                          angles_x: Tensor,
                          angles_y: Tensor) -> Tensor:
        """应用2D旋转"""
        batch_size, num_patches, d_model = x.shape
        height = width = int(math.sqrt(num_patches))
        
        # 重塑angles以匹配patches顺序
        angles_x_flat = angles_x.view(num_patches, self.d_pairs_per_dim)
        angles_y_flat = angles_y.view(num_patches, self.d_pairs_per_dim)
        
        # 合并x和y的角度
        angles = torch.cat([angles_x_flat, angles_y_flat], dim=1)  # (num_patches, d_pairs)
        
        # 重塑为二维对
        x_pairs = x.view(batch_size, num_patches, self.d_pairs, 2)
        
        # 计算cos/sin
        cos_vals = torch.cos(angles).unsqueeze(0).unsqueeze(-1)  # (1, num_patches, d_pairs, 1)
        sin_vals = torch.sin(angles).unsqueeze(0).unsqueeze(-1)  # (1, num_patches, d_pairs, 1)
        
        # 旋转变换
        x1, x2 = x_pairs[..., 0:1], x_pairs[..., 1:2]
        x1_new = cos_vals * x1 - sin_vals * x2
        x2_new = sin_vals * x1 + cos_vals * x2
        
        # 重新组合
        x_new = torch.cat([x1_new, x2_new], dim=-1)
        
        return x_new.view(batch_size, num_patches, d_model)
    
    def forward(self,
                q: Tensor,
                k: Tensor,
                height: Optional[int] = None,
                width: Optional[int] = None) -> Tuple[Tensor, Tensor]:
        """前向传播"""
        batch_size, num_patches, d_model = q.shape
        
        # 推导图像尺寸
        if height is None or width is None:
            height = width = int(math.sqrt(num_patches))
        
        # 计算2D角度
        angles_x, angles_y = self._compute_2d_angles(height, width, q.device, q.dtype)
        
        # 应用旋转
        q_rotated = self._apply_2d_rotation(q, angles_x, angles_y)
        k_rotated = self._apply_2d_rotation(k, angles_x, angles_y)
        
        return q_rotated, k_rotated