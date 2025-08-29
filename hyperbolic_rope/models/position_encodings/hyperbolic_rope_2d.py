"""
2D Hyperbolic RoPE (H2D-RoPE)

2D视觉补丁的超曲位置编码实现，专为ViT等视觉Transformer设计。
核心数学理论：
- 2D位置：每个patch有坐标(x,y)
- 双曲参数：α_k = φ_kx * x + φ_ky * y  
- 方向向量：(φ_kx, φ_ky)可学习，支持不同初始化策略
- 分辨率外推：直接扩展坐标网格，无需重新训练权重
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

# 继承1D版本的工具
from .hyperbolic_rope_1d import NumericalStabilizer, EPSILON, MAX_ALPHA, MIN_PHI


class CoordinateSystem(Enum):
    """坐标系类型"""
    UNIT = "unit"           # [0, 1] x [0, 1]
    CENTERED = "centered"   # [-1, 1] x [-1, 1]  
    PIXEL = "pixel"         # [0, H] x [0, W]


class DirectionInit(Enum):
    """方向向量初始化策略"""
    UNIFORM = "uniform"     # 均匀角度分布
    RANDOM = "random"       # 随机初始化
    LEARNED = "learned"     # 端到端学习
    RADIAL = "radial"       # 径向模式


@dataclass
class H2DRoPEConfig:
    """H2D-RoPE配置类"""
    
    # 基础参数
    d_model: int = 768  # 模型维度
    patch_size: int = 16  # 补丁大小
    
    # 2D网格参数
    max_height: int = 224  # 最大图像高度
    max_width: int = 224   # 最大图像宽度
    coordinate_system: CoordinateSystem = CoordinateSystem.UNIT
    
    # 频率与方向参数（核心）
    rho_min: float = 1e-4  # 最小径向频率
    rho_ratio: float = 1.3  # 径向频率比例
    direction_init: DirectionInit = DirectionInit.UNIFORM
    learnable_directions: bool = True  # 方向向量是否可学习
    
    # 双曲参数
    alpha_max: float = 8.0  # 最大双曲参数
    alpha_compression: str = "tanh"  # 压缩函数
    
    # 数值稳定性
    epsilon: float = EPSILON
    gradient_clipping: float = 1.0
    use_cache: bool = True
    
    # 分辨率外推
    enable_extrapolation: bool = True  # 启用分辨率外推
    extrapolation_factor: float = 4.0  # 最大外推倍数
    
    # 高级选项
    per_head_directions: bool = False  # 每个注意力头独立方向
    symmetric_directions: bool = False  # 强制x/y方向对称
    
    # 调试选项
    debug_mode: bool = False
    monitor_numerical_stability: bool = True


class DirectionVectorGenerator:
    """方向向量生成器"""
    
    @staticmethod
    def generate_uniform_directions(d_pairs: int, 
                                  device: torch.device, 
                                  dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        """生成均匀分布的方向向量"""
        # 角度均匀分布在[0, 2π)
        angles = torch.linspace(0, 2 * math.pi, d_pairs + 1, device=device, dtype=dtype)[:-1]
        
        phi_x = torch.cos(angles)
        phi_y = torch.sin(angles)
        
        return phi_x, phi_y
    
    @staticmethod  
    def generate_random_directions(d_pairs: int,
                                 device: torch.device,
                                 dtype: torch.dtype,
                                 seed: Optional[int] = None) -> Tuple[Tensor, Tensor]:
        """生成随机方向向量"""
        if seed is not None:
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)
        else:
            generator = None
            
        # 随机角度
        angles = 2 * math.pi * torch.rand(d_pairs, device=device, dtype=dtype, generator=generator)
        
        phi_x = torch.cos(angles)
        phi_y = torch.sin(angles)
        
        return phi_x, phi_y
    
    @staticmethod
    def generate_radial_directions(d_pairs: int,
                                 device: torch.device, 
                                 dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        """生成径向模式的方向向量"""
        # 低频主要是水平/垂直，高频更多对角线
        k_indices = torch.arange(d_pairs, device=device, dtype=dtype)
        
        # 角度从0逐渐增加到π/2
        angles = (k_indices / (d_pairs - 1)) * (math.pi / 2)
        
        phi_x = torch.cos(angles)
        phi_y = torch.sin(angles)
        
        return phi_x, phi_y


class H2DRoPECache:
    """H2D-RoPE预计算缓存"""
    
    def __init__(self, config: H2DRoPEConfig):
        self.config = config
        self.cache = {}
    
    def get_cached_values(self, 
                         height: int,
                         width: int, 
                         device: torch.device,
                         dtype: torch.dtype,
                         phi_x: Tensor,
                         phi_y: Tensor) -> Tuple[Tensor, Tensor]:
        """获取缓存的cosh/sinh值"""
        # 使用方向向量的哈希作为缓存键的一部分
        phi_hash = hash((phi_x.data_ptr(), phi_y.data_ptr()))
        cache_key = (height, width, device, dtype, phi_hash)
        
        if cache_key not in self.cache:
            self._precompute_cache(height, width, device, dtype, phi_x, phi_y, cache_key)
        
        return self.cache[cache_key]
    
    def _precompute_cache(self, 
                         height: int, 
                         width: int,
                         device: torch.device,
                         dtype: torch.dtype,
                         phi_x: Tensor,
                         phi_y: Tensor,
                         cache_key: Any):
        """预计算2D cosh/sinh缓存"""
        # 生成坐标网格
        coords_y, coords_x = self._generate_coordinate_grid(height, width, device, dtype)
        
        # 生成径向频率
        d_pairs = len(phi_x)
        rho_values = self._generate_radial_frequencies(d_pairs, device, dtype)
        
        # 计算所有位置的α值
        # coords: (H, W), phi/rho: (d_pairs,)
        # 输出: (H, W, d_pairs)
        alpha_x = coords_x.unsqueeze(2) * (phi_x * rho_values).unsqueeze(0).unsqueeze(0)
        alpha_y = coords_y.unsqueeze(2) * (phi_y * rho_values).unsqueeze(0).unsqueeze(0)
        alphas = alpha_x + alpha_y  # (H, W, d_pairs)
        
        # 应用压缩
        alphas = NumericalStabilizer.compress_alpha(
            alphas,
            self.config.alpha_max,
            self.config.alpha_compression
        )
        
        # 计算cosh/sinh
        cosh_vals, sinh_vals = NumericalStabilizer.safe_cosh_sinh(alphas, self.config.epsilon)
        
        self.cache[cache_key] = (cosh_vals, sinh_vals)
    
    def _generate_coordinate_grid(self, 
                                height: int, 
                                width: int,
                                device: torch.device, 
                                dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        """生成坐标网格"""
        if self.config.coordinate_system == CoordinateSystem.UNIT:
            # [0, 1] x [0, 1]
            y_coords = torch.linspace(0, 1, height, device=device, dtype=dtype)
            x_coords = torch.linspace(0, 1, width, device=device, dtype=dtype)
        elif self.config.coordinate_system == CoordinateSystem.CENTERED:
            # [-1, 1] x [-1, 1]
            y_coords = torch.linspace(-1, 1, height, device=device, dtype=dtype)
            x_coords = torch.linspace(-1, 1, width, device=device, dtype=dtype)
        elif self.config.coordinate_system == CoordinateSystem.PIXEL:
            # [0, H] x [0, W]
            y_coords = torch.arange(height, device=device, dtype=dtype)
            x_coords = torch.arange(width, device=device, dtype=dtype)
        else:
            raise ValueError(f"未知的坐标系: {self.config.coordinate_system}")
        
        # 创建网格
        coords_y, coords_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
        
        return coords_y, coords_x
    
    def _generate_radial_frequencies(self, 
                                   d_pairs: int, 
                                   device: torch.device, 
                                   dtype: torch.dtype) -> Tensor:
        """生成径向频率序列"""
        k_indices = torch.arange(d_pairs, device=device, dtype=dtype)
        rho_values = self.config.rho_min * (self.config.rho_ratio ** k_indices)
        return rho_values


class H2DRoPE(nn.Module):
    """
    2D Hyperbolic RoPE核心实现
    
    基于2D Lorentz boost的超曲位置编码：
    1. 每个patch位置为(x,y)坐标
    2. 双曲参数：α_k = φ_kx * x + φ_ky * y
    3. 方向向量(φ_kx, φ_ky)可学习，支持多种初始化
    4. 直接支持分辨率外推，无需重新训练
    """
    
    def __init__(self, config: H2DRoPEConfig):
        super().__init__()
        self.config = config
        
        # 维度检查
        if config.d_model % 2 != 0:
            raise ValueError(f"d_model={config.d_model}必须是偶数（二维分组）")
        
        self.d_pairs = config.d_model // 2
        
        # 径向频率参数
        self.register_buffer('rho_params', self._init_radial_frequencies())
        
        # 方向向量参数
        if config.learnable_directions:
            phi_x_init, phi_y_init = self._init_direction_vectors()
            self.phi_x = nn.Parameter(phi_x_init)
            self.phi_y = nn.Parameter(phi_y_init)
        else:
            phi_x_init, phi_y_init = self._init_direction_vectors()
            self.register_buffer('phi_x', phi_x_init)
            self.register_buffer('phi_y', phi_y_init)
        
        # 数值稳定器
        self.stabilizer = NumericalStabilizer()
        
        # 预计算缓存
        if config.use_cache:
            self.cache = H2DRoPECache(config)
        else:
            self.cache = None
        
        # 调试统计
        if config.debug_mode:
            self.debug_stats = {}
    
    def _init_radial_frequencies(self) -> Tensor:
        """初始化径向频率"""
        k_indices = torch.arange(self.d_pairs, dtype=torch.float32)
        rho_values = self.config.rho_min * (self.config.rho_ratio ** k_indices)
        
        # 确保频率在合理范围内
        rho_values = torch.clamp(rho_values, MIN_PHI, self.config.rho_min * 100)
        
        return rho_values
    
    def _init_direction_vectors(self) -> Tuple[Tensor, Tensor]:
        """初始化方向向量"""
        device = torch.device('cpu')  # 初始化时使用CPU
        dtype = torch.float32
        
        if self.config.direction_init == DirectionInit.UNIFORM:
            phi_x, phi_y = DirectionVectorGenerator.generate_uniform_directions(
                self.d_pairs, device, dtype
            )
        elif self.config.direction_init == DirectionInit.RANDOM:
            phi_x, phi_y = DirectionVectorGenerator.generate_random_directions(
                self.d_pairs, device, dtype, seed=42
            )
        elif self.config.direction_init == DirectionInit.RADIAL:
            phi_x, phi_y = DirectionVectorGenerator.generate_radial_directions(
                self.d_pairs, device, dtype
            )
        elif self.config.direction_init == DirectionInit.LEARNED:
            # 从小随机值开始
            phi_x = 0.01 * torch.randn(self.d_pairs, device=device, dtype=dtype)
            phi_y = 0.01 * torch.randn(self.d_pairs, device=device, dtype=dtype)
        else:
            raise ValueError(f"未知的方向初始化策略: {self.config.direction_init}")
        
        # 对称性约束
        if self.config.symmetric_directions:
            phi_y = phi_x.clone()
        
        return phi_x, phi_y
    
    def _compute_2d_alphas(self, height: int, width: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        """计算2D双曲参数α"""
        # 生成坐标网格
        if self.config.coordinate_system == CoordinateSystem.UNIT:
            y_coords = torch.linspace(0, 1, height, device=device, dtype=dtype)
            x_coords = torch.linspace(0, 1, width, device=device, dtype=dtype)
        elif self.config.coordinate_system == CoordinateSystem.CENTERED:
            y_coords = torch.linspace(-1, 1, height, device=device, dtype=dtype)
            x_coords = torch.linspace(-1, 1, width, device=device, dtype=dtype)
        elif self.config.coordinate_system == CoordinateSystem.PIXEL:
            y_coords = torch.arange(height, device=device, dtype=dtype) / height
            x_coords = torch.arange(width, device=device, dtype=dtype) / width
        
        coords_y, coords_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
        
        # 计算α = φ_x * x + φ_y * y (乘以径向频率)
        # coords: (H, W), phi/rho: (d_pairs,)
        # 输出: (H, W, d_pairs)
        alpha_x = coords_x.unsqueeze(2) * (self.phi_x * self.rho_params).unsqueeze(0).unsqueeze(0)
        alpha_y = coords_y.unsqueeze(2) * (self.phi_y * self.rho_params).unsqueeze(0).unsqueeze(0)
        alphas = alpha_x + alpha_y
        
        # 应用数值稳定性压缩
        alphas = self.stabilizer.compress_alpha(
            alphas,
            self.config.alpha_max,
            self.config.alpha_compression
        )
        
        return alphas
    
    def _apply_2d_lorentz_boost(self,
                               x: Tensor,
                               alphas: Tensor,
                               apply_minkowski: bool = False) -> Tensor:
        """
        应用2D Lorentz boost变换
        
        Args:
            x: 输入张量，shape: (batch_size, num_patches, d_model)
            alphas: 双曲参数，shape: (height, width, d_pairs)
            apply_minkowski: 是否应用Minkowski度量
        
        Returns:
            变换后的张量
        """
        batch_size, num_patches, d_model = x.shape
        height = width = int(math.sqrt(num_patches))  # 假设方形图像
        
        # 重塑alphas以匹配patches顺序
        alphas_flat = alphas.view(num_patches, self.d_pairs)  # (num_patches, d_pairs)
        
        # 重塑x为二维对
        x_pairs = x.view(batch_size, num_patches, self.d_pairs, 2)
        
        # 计算cosh/sinh
        cosh_vals, sinh_vals = self.stabilizer.safe_cosh_sinh(alphas_flat, self.config.epsilon)
        
        # 添加batch维度
        cosh_vals = cosh_vals.unsqueeze(0).unsqueeze(-1)  # (1, num_patches, d_pairs, 1)
        sinh_vals = sinh_vals.unsqueeze(0).unsqueeze(-1)  # (1, num_patches, d_pairs, 1)
        
        # Lorentz boost变换
        x1, x2 = x_pairs[..., 0:1], x_pairs[..., 1:2]
        
        x1_new = cosh_vals * x1 + sinh_vals * x2
        x2_new = sinh_vals * x1 + cosh_vals * x2
        
        # 重新组合
        x_new = torch.cat([x1_new, x2_new], dim=-1)
        
        # 应用Minkowski度量
        if apply_minkowski:
            minkowski_sign = torch.tensor([1.0, -1.0], device=x.device, dtype=x.dtype)
            minkowski_sign = minkowski_sign.repeat(self.d_pairs)
            x_new = x_new * minkowski_sign
        
        # 恢复原始形状
        x_new = x_new.view(batch_size, num_patches, d_model)
        
        return x_new
    
    def forward(self,
                q: Tensor,
                k: Tensor,
                height: Optional[int] = None,
                width: Optional[int] = None) -> Tuple[Tensor, Tensor]:
        """
        前向传播
        
        Args:
            q: 查询张量，shape: (batch_size, num_patches, d_model)
            k: 键张量，shape: (batch_size, num_patches, d_model)
            height: 图像高度（patch数）
            width: 图像宽度（patch数）
        
        Returns:
            变换后的(q, k)元组
        """
        batch_size, num_patches, d_model = q.shape
        
        # 推导图像尺寸
        if height is None or width is None:
            height = width = int(math.sqrt(num_patches))
            if height * width != num_patches:
                raise ValueError(f"无法从num_patches={num_patches}推导方形尺寸")
        
        # 计算2D双曲参数
        alphas = self._compute_2d_alphas(height, width, q.device, q.dtype)
        
        # 应用Lorentz boost
        q_rotated = self._apply_2d_lorentz_boost(q, alphas, apply_minkowski=False)
        k_rotated = self._apply_2d_lorentz_boost(k, alphas, apply_minkowski=True)
        
        # 数值健康检查
        if self.config.debug_mode and self.config.monitor_numerical_stability:
            self.debug_stats.update(self.stabilizer.check_numerical_health(q_rotated, "q_rotated_2d"))
            self.debug_stats.update(self.stabilizer.check_numerical_health(k_rotated, "k_rotated_2d"))
            self.debug_stats.update(self.stabilizer.check_numerical_health(alphas, "alphas_2d"))
        
        return q_rotated, k_rotated
    
    def extrapolate_to_resolution(self,
                                q: Tensor,
                                k: Tensor,
                                target_height: int,
                                target_width: int) -> Tuple[Tensor, Tensor]:
        """
        分辨率外推功能
        
        直接将模型应用到更高分辨率，无需重新训练权重
        """
        if not self.config.enable_extrapolation:
            raise RuntimeError("分辨率外推功能未启用")
        
        # 检查外推倍数
        original_size = int(math.sqrt(q.shape[1]))
        max_extrapolation = original_size * self.config.extrapolation_factor
        
        if target_height > max_extrapolation or target_width > max_extrapolation:
            warnings.warn(f"外推尺寸({target_height}x{target_width})超过推荐限制({max_extrapolation}x{max_extrapolation})")
        
        return self.forward(q, k, target_height, target_width)
    
    def get_effective_frequencies(self) -> Tuple[Tensor, Tensor]:
        """获取有效频率（方向向量 × 径向频率）"""
        eff_freq_x = self.phi_x * self.rho_params
        eff_freq_y = self.phi_y * self.rho_params
        return eff_freq_x, eff_freq_y
    
    def extra_repr(self) -> str:
        """模块字符串表示"""
        return (f'd_model={self.config.d_model}, '
                f'max_resolution={self.config.max_height}x{self.config.max_width}, '
                f'rho_min={self.config.rho_min:.2e}, '
                f'direction_init={self.config.direction_init.value}, '
                f'learnable_directions={self.config.learnable_directions}, '
                f'alpha_max={self.config.alpha_max}')