"""
消融研究变体

实现H2-RoPE研究方案中要求的所有消融实验变体：
1. 仅改度量（欧式→Minkowski），旋转仍用RoPE
2. 仅改核（cos/sin→cosh/sinh），点积仍用欧式
3. φ频谱：固定几何频谱 vs 可学习
4. 快速率压缩策略：tanh vs clip vs log-cosh约束
5. Hybrid-PE的λ：0/0.25/0.5/0.75/1.0
6. 推理长度外推：仅改变长度/分辨率 vs 同时OOD主题/领域
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional, Dict, Any, List, Union
from dataclasses import dataclass
from enum import Enum
import math

from .position_encodings.hyperbolic_rope_1d import H1DRoPE, H1DRoPEConfig
from .position_encodings.hybrid_rope import HybridRoPE, HybridRoPEConfig, MixingStrategy
from .position_encodings.classical_rope import ClassicalRoPE, ClassicalRoPEConfig


class AblationVariantType(Enum):
    """消融变体类型"""
    METRIC_ONLY = "metric_only"           # 仅改度量
    KERNEL_ONLY = "kernel_only"           # 仅改核函数
    FIXED_SPECTRUM = "fixed_spectrum"     # 固定频谱
    LEARNABLE_SPECTRUM = "learnable_spectrum"  # 可学习频谱
    COMPRESSION_TANH = "compression_tanh"  # tanh压缩
    COMPRESSION_CLIP = "compression_clip"  # clip压缩
    COMPRESSION_LOGCOSH = "compression_logcosh"  # log-cosh压缩
    HYBRID_LAMBDA_0 = "hybrid_lambda_0"    # λ=0 (纯H2-RoPE)
    HYBRID_LAMBDA_25 = "hybrid_lambda_25"  # λ=0.25
    HYBRID_LAMBDA_50 = "hybrid_lambda_50"  # λ=0.5
    HYBRID_LAMBDA_75 = "hybrid_lambda_75"  # λ=0.75
    HYBRID_LAMBDA_100 = "hybrid_lambda_100" # λ=1.0 (纯RoPE)


class AblationExperimentSuite:
    """消融实验套件"""
    
    @staticmethod
    def create_ablation_configs() -> Dict[AblationVariantType, Dict[str, Any]]:
        """创建所有消融实验配置"""
        configs = {}
        
        # 基础配置
        base_config = {
            'd_model': 768,
            'max_seq_len': 2048,
            'phi_min': 1e-4,
            'freq_ratio': 1.3,
            'alpha_max': 8.0,
            'learnable_freq': True
        }
        
        # 1. 仅改度量（使用MinkowskiOnlyRoPE）
        configs[AblationVariantType.METRIC_ONLY] = {
            **base_config,
            'variant_type': 'metric_only'
        }
        
        # 2. 仅改核函数（使用KernelOnlyRoPE）
        configs[AblationVariantType.KERNEL_ONLY] = {
            **base_config,
            'variant_type': 'kernel_only'
        }
        
        # 3. 固定vs可学习频谱
        configs[AblationVariantType.FIXED_SPECTRUM] = {
            **base_config,
            'learnable_freq': False
        }
        
        configs[AblationVariantType.LEARNABLE_SPECTRUM] = {
            **base_config,
            'learnable_freq': True
        }
        
        # 4. 压缩策略变体
        for compression_type in ['tanh', 'clip', 'sigmoid']:
            variant_type = getattr(AblationVariantType, f'COMPRESSION_{compression_type.upper()}')
            configs[variant_type] = {
                **base_config,
                'alpha_compression': compression_type
            }
        
        # 5. 混合权重变体
        lambda_values = [0.0, 0.25, 0.5, 0.75, 1.0]
        for i, lambda_val in enumerate(lambda_values):
            variant_key = f'HYBRID_LAMBDA_{int(lambda_val * 100)}'
            variant_type = getattr(AblationVariantType, variant_key)
            configs[variant_type] = {
                **base_config,
                'mixing_strategy': MixingStrategy.FIXED,
                'initial_lambda': lambda_val
            }
        
        return configs
    
    @staticmethod
    def create_ablation_models(base_config: Dict[str, Any]) -> Dict[AblationVariantType, nn.Module]:
        """创建所有消融实验模型"""
        configs = AblationExperimentSuite.create_ablation_configs()
        models = {}
        
        for variant_type, config in configs.items():
            # 合并基础配置
            merged_config = {**base_config, **config}
            
            # 创建对应的变体模型
            if variant_type == AblationVariantType.METRIC_ONLY:
                models[variant_type] = MinkowskiOnlyRoPE(merged_config)
            elif variant_type == AblationVariantType.KERNEL_ONLY:
                models[variant_type] = KernelOnlyRoPE(merged_config)
            elif 'HYBRID_LAMBDA' in variant_type.name:
                # 混合模型
                hybrid_config = HybridRoPEConfig(
                    d_model=merged_config['d_model'],
                    dimension_type='1d',
                    mixing_strategy=merged_config['mixing_strategy'],
                    initial_lambda=merged_config['initial_lambda']
                )
                models[variant_type] = HybridRoPE(hybrid_config)
            else:
                # 标准H2-RoPE变体
                h2rope_config = H1DRoPEConfig(**merged_config)
                models[variant_type] = H1DRoPE(h2rope_config)
        
        return models


class MinkowskiOnlyRoPE(nn.Module):
    """
    仅改度量的RoPE变体
    
    使用经典RoPE的旋转变换，但应用Minkowski度量进行点积计算
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.d_model = config['d_model']
        
        # 使用经典RoPE进行旋转
        rope_config = ClassicalRoPEConfig(
            d_model=config['d_model'],
            max_seq_len=config['max_seq_len'],
            base_frequency=config.get('base_frequency', 10000.0)
        )
        self.classical_rope = ClassicalRoPE(rope_config)
    
    def forward(self, q: Tensor, k: Tensor, positions: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """前向传播"""
        # 使用经典RoPE旋转
        q_rotated, k_rotated = self.classical_rope(q, k, positions)
        
        # 对K应用Minkowski签名（仅改度量）
        from .position_encodings.rope_utils import MinkowskiProjection
        k_minkowski = MinkowskiProjection.apply_minkowski_signature(k_rotated)
        
        return q_rotated, k_minkowski


class KernelOnlyRoPE(nn.Module):
    """
    仅改核函数的RoPE变体
    
    使用双曲函数cosh/sinh替代cos/sin，但保持欧式点积
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.d_model = config['d_model']
        self.d_pairs = config['d_model'] // 2
        
        # 频率参数
        self.freq_params = nn.Parameter(self._init_frequencies())
        
        # 数值稳定器
        from .position_encodings.hyperbolic_rope_1d import NumericalStabilizer
        self.stabilizer = NumericalStabilizer()
    
    def _init_frequencies(self) -> Tensor:
        """初始化频率参数"""
        k_indices = torch.arange(self.d_pairs, dtype=torch.float32)
        freqs = self.config['phi_min'] * (self.config['freq_ratio'] ** k_indices)
        return freqs
    
    def forward(self, q: Tensor, k: Tensor, positions: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """前向传播"""
        batch_size, seq_len, d_model = q.shape
        
        if positions is None:
            positions = torch.arange(seq_len, device=q.device, dtype=q.dtype)
        
        # 计算双曲参数α
        alphas = positions.unsqueeze(1) * self.freq_params.unsqueeze(0)
        alphas = self.stabilizer.compress_alpha(alphas, self.config['alpha_max'], 'tanh')
        
        # 使用双曲函数（仅改核）
        cosh_vals, sinh_vals = self.stabilizer.safe_cosh_sinh(alphas)
        
        # 应用变换（类似Lorentz boost但保持欧式点积）
        q_transformed = self._apply_hyperbolic_transform(q, cosh_vals, sinh_vals)
        k_transformed = self._apply_hyperbolic_transform(k, cosh_vals, sinh_vals)
        
        # 注意：这里不应用Minkowski签名，保持欧式点积
        return q_transformed, k_transformed
    
    def _apply_hyperbolic_transform(self, x: Tensor, cosh_vals: Tensor, sinh_vals: Tensor) -> Tensor:
        """应用双曲变换"""
        original_shape = x.shape
        x_pairs = x.view(*original_shape[:-1], self.d_pairs, 2)
        
        cosh_vals = cosh_vals.unsqueeze(-1)
        sinh_vals = sinh_vals.unsqueeze(-1)
        
        x1, x2 = x_pairs[..., 0:1], x_pairs[..., 1:2]
        x1_new = cosh_vals * x1 + sinh_vals * x2
        x2_new = sinh_vals * x1 + cosh_vals * x2
        
        x_new = torch.cat([x1_new, x2_new], dim=-1)
        return x_new.view(original_shape)


class FrequencySpectrumAnalyzer:
    """频谱分析器"""
    
    @staticmethod
    def analyze_spectrum(model: nn.Module) -> Dict[str, Any]:
        """分析模型的频谱特征"""
        analysis = {}
        
        # 查找频率参数
        freq_params = []
        for name, param in model.named_parameters():
            if 'freq' in name.lower() or 'phi' in name.lower():
                freq_params.append((name, param))
        
        analysis['frequency_parameters'] = []
        for name, param in freq_params:
            param_analysis = {
                'name': name,
                'shape': list(param.shape),
                'min_freq': param.min().item(),
                'max_freq': param.max().item(),
                'mean_freq': param.mean().item(),
                'std_freq': param.std().item(),
                'requires_grad': param.requires_grad
            }
            analysis['frequency_parameters'].append(param_analysis)
        
        return analysis
    
    @staticmethod
    def compare_spectra(models: Dict[str, nn.Module]) -> Dict[str, Any]:
        """对比不同模型的频谱"""
        comparison = {}
        
        for model_name, model in models.items():
            comparison[model_name] = FrequencySpectrumAnalyzer.analyze_spectrum(model)
        
        return comparison


class CompressionStrategyTester:
    """压缩策略测试器"""
    
    @staticmethod
    def test_compression_methods(alpha_values: Tensor, alpha_max: float = 8.0) -> Dict[str, Tensor]:
        """测试不同压缩方法的效果"""
        from .position_encodings.hyperbolic_rope_1d import NumericalStabilizer
        
        results = {}
        
        # tanh压缩
        results['tanh'] = NumericalStabilizer.compress_alpha(alpha_values, alpha_max, 'tanh')
        
        # clip压缩
        results['clip'] = NumericalStabilizer.compress_alpha(alpha_values, alpha_max, 'clip')
        
        # sigmoid压缩
        results['sigmoid'] = NumericalStabilizer.compress_alpha(alpha_values, alpha_max, 'sigmoid')
        
        return results
    
    @staticmethod
    def analyze_compression_effects(alpha_values: Tensor, alpha_max: float = 8.0) -> Dict[str, Any]:
        """分析压缩效果"""
        results = CompressionStrategyTester.test_compression_methods(alpha_values, alpha_max)
        
        analysis = {}
        for method, compressed_values in results.items():
            analysis[method] = {
                'range_preservation': (compressed_values.max() - compressed_values.min()).item(),
                'saturation_ratio': (torch.abs(compressed_values) >= alpha_max * 0.95).float().mean().item(),
                'gradient_flow': torch.autograd.grad(compressed_values.sum(), alpha_values, retain_graph=True)[0].norm().item()
            }
        
        return analysis


class LongContextExtrapolationTester:
    """长上下文外推测试器"""
    
    @staticmethod
    def create_extrapolation_test_suite(base_model: nn.Module, 
                                       test_lengths: List[int],
                                       base_length: int = 2048) -> Dict[str, Dict[str, Any]]:
        """创建外推测试套件"""
        test_suite = {}
        
        for test_length in test_lengths:
            extrapolation_factor = test_length / base_length
            
            # 生成测试数据
            batch_size = 2
            d_model = base_model.d_model if hasattr(base_model, 'd_model') else 768
            
            test_q = torch.randn(batch_size, test_length, d_model)
            test_k = torch.randn(batch_size, test_length, d_model)
            
            test_info = {
                'test_length': test_length,
                'extrapolation_factor': extrapolation_factor,
                'test_data': (test_q, test_k),
                'stability_metrics': {}
            }
            
            # 运行模型并收集稳定性指标
            try:
                with torch.no_grad():
                    q_out, k_out = base_model(test_q, test_k)
                    
                    # 计算稳定性指标
                    test_info['stability_metrics'] = {
                        'q_norm_mean': q_out.norm(dim=-1).mean().item(),
                        'q_norm_std': q_out.norm(dim=-1).std().item(),
                        'k_norm_mean': k_out.norm(dim=-1).mean().item(), 
                        'k_norm_std': k_out.norm(dim=-1).std().item(),
                        'has_nan': torch.isnan(q_out).any().item() or torch.isnan(k_out).any().item(),
                        'has_inf': torch.isinf(q_out).any().item() or torch.isinf(k_out).any().item()
                    }
                    test_info['success'] = True
                    
            except Exception as e:
                test_info['success'] = False
                test_info['error'] = str(e)
            
            test_suite[f'length_{test_length}'] = test_info
        
        return test_suite


class HybridWeightAnalyzer:
    """混合权重分析器"""
    
    @staticmethod
    def analyze_mixing_weights(hybrid_model: HybridRoPE, 
                             input_data: Tensor) -> Dict[str, Any]:
        """分析混合权重的行为"""
        analysis = {}
        
        # 获取当前权重摘要
        weight_summary = hybrid_model.get_mixing_weights_summary()
        analysis['weight_summary'] = weight_summary
        
        # 分析权重随训练步数的变化（如果是调度模式）
        if hasattr(hybrid_model, 'scheduler') and hybrid_model.scheduler is not None:
            scheduler_analysis = {
                'current_step': hybrid_model.scheduler.current_step,
                'schedule_type': hybrid_model.config.schedule_type.value,
                'initial_lambda': hybrid_model.config.initial_lambda,
                'final_lambda': hybrid_model.config.final_lambda
            }
            analysis['scheduler_analysis'] = scheduler_analysis
        
        # 计算梯度流分析（如果权重可学习）
        if hybrid_model.config.mixing_strategy == MixingStrategy.LEARNABLE:
            q_dummy, k_dummy = input_data.chunk(2, dim=0)
            q_out, k_out = hybrid_model(q_dummy, k_dummy)
            
            # 计算损失用于梯度计算
            dummy_loss = (q_out.sum() + k_out.sum())
            
            # 计算对混合权重的梯度
            if hasattr(hybrid_model, 'lambda_logit'):
                grad = torch.autograd.grad(dummy_loss, hybrid_model.lambda_logit, retain_graph=True)
                analysis['gradient_analysis'] = {
                    'lambda_gradient_norm': grad[0].norm().item(),
                    'lambda_value': torch.sigmoid(hybrid_model.lambda_logit).item()
                }
        
        return analysis
    
    @staticmethod
    def create_lambda_sweep_experiment(base_config: Dict[str, Any],
                                     lambda_values: List[float] = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]) -> Dict[float, HybridRoPE]:
        """创建λ扫描实验"""
        models = {}
        
        for lambda_val in lambda_values:
            config = HybridRoPEConfig(
                d_model=base_config['d_model'],
                dimension_type='1d',
                mixing_strategy=MixingStrategy.FIXED,
                initial_lambda=lambda_val
            )
            models[lambda_val] = HybridRoPE(config)
        
        return models


# 导出主要类
__all__ = [
    'AblationVariantType',
    'AblationExperimentSuite', 
    'MinkowskiOnlyRoPE',
    'KernelOnlyRoPE',
    'FrequencySpectrumAnalyzer',
    'CompressionStrategyTester',
    'LongContextExtrapolationTester',
    'HybridWeightAnalyzer'
]