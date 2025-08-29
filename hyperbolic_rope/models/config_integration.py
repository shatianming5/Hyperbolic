"""
配置集成模块

实现现有配置系统与新模型架构的完美兼容：
- 配置转换：H2RoPEExperimentConfig → 新模型配置
- 反向兼容：保持现有配置接口不变
- 自动推导：根据任务类型自动选择模型
- 参数映射：统一的参数命名和转换
"""

import torch
import warnings
from typing import Dict, Any, Optional, Union, List, Type
from dataclasses import asdict
from enum import Enum

# 导入现有配置系统
from ..configs.base_config import H2RoPEExperimentConfig, H2RoPEConfig, ModelConfig, DataConfig, TrainingConfig

# 导入新模型配置
from .transformers.text_transformer import H2TransformerConfig
from .transformers.vision_transformer import H2ViTConfig
from .transformers.multimodal_transformer import H2MultimodalConfig, MultimodalFusionType, PoolingStrategy
from .transformers.attention_layers import PositionEncodingType
from .transformers.model_factory import H2ModelFactory, ModelType, ModelScale

# 导入位置编码配置
from .position_encodings.hyperbolic_rope_1d import H1DRoPEConfig
from .position_encodings.hyperbolic_rope_2d import H2DRoPEConfig, CoordinateSystem, DirectionInit
from .position_encodings.hybrid_rope import HybridRoPEConfig, MixingStrategy, ScheduleType

# 导入语义标准化系统
from ..configs.semantic_standardization import (
    get_semantic_converter, standardize_config_semantics, 
    ParameterRegistry, SemanticConverter,
    safe_convert_hybrid_ratio, safe_convert_frequency_params
)


class ConfigConverter:
    """配置转换器"""
    
    @staticmethod
    def _safe_convert_phi_min(base_frequency: float) -> float:
        """
        安全转换phi_min参数（使用标准化语义转换器）
        """
        converter = get_semantic_converter()
        return converter.convert_base_freq_to_phi_min(base_frequency)
    
    @staticmethod 
    def _safe_convert_freq_ratio(frequency_decay_rate: float) -> float:
        """
        安全转换freq_ratio参数（使用标准化语义转换器）
        """
        converter = get_semantic_converter()
        return converter.convert_decay_rate_to_freq_ratio(frequency_decay_rate)
    
    @staticmethod
    def _safe_convert_lambda(text_hybrid_ratio: float) -> float:
        """
        安全转换lambda参数（使用标准化语义转换器）
        """
        converter = get_semantic_converter()
        return converter.convert_h2rope_ratio_to_lambda(text_hybrid_ratio)
    
    @staticmethod
    def _validate_converted_config(config_dict: Dict[str, Any]) -> List[str]:
        """
        验证转换后配置的合理性
        
        Args:
            config_dict: 转换后的配置字典
            
        Returns:
            警告信息列表
        """
        warnings_list = []
        rope_config = config_dict.get('rope_config', {})
        
        # 验证基础参数
        if config_dict.get('d_model', 0) % 2 != 0:
            warnings_list.append("d_model必须是偶数（H2-RoPE需要二维分组）")
        
        if config_dict.get('d_model', 0) % config_dict.get('num_heads', 1) != 0:
            warnings_list.append("d_model必须能被num_heads整除")
        
        # 验证频率参数
        phi_min = rope_config.get('phi_min', 0)
        if phi_min <= 0 or phi_min > 0.1:
            warnings_list.append(f"phi_min({phi_min})不在合理范围(0, 0.1]内")
        
        freq_ratio = rope_config.get('freq_ratio', 1)
        if freq_ratio <= 1.0 or freq_ratio > 10:
            warnings_list.append(f"freq_ratio({freq_ratio})不在合理范围(1.0, 10.0]内")
        
        # 验证双曲参数
        alpha_max = rope_config.get('alpha_max', 0)
        if alpha_max <= 0 or alpha_max > 20:
            warnings_list.append(f"alpha_max({alpha_max})不在合理范围(0, 20]内")
        
        # 验证混合参数
        lambda_val = rope_config.get('initial_lambda', -1)
        if not (0 <= lambda_val <= 1):
            warnings_list.append(f"initial_lambda({lambda_val})不在合理范围[0, 1]内")
        
        return warnings_list
    
    @staticmethod
    def h2rope_config_to_model_configs(h2rope_config: H2RoPEExperimentConfig) -> Dict[str, Any]:
        """
        将H2RoPEExperimentConfig转换为新模型配置（使用语义标准化）
        
        Args:
            h2rope_config: H2-RoPE实验配置
            
        Returns:
            包含所有模型配置的字典
        """
        # 首先进行语义标准化验证
        raw_config = h2rope_config.to_dict()
        standardized_config = standardize_config_semantics(raw_config, "config_integration")
        
        model_cfg = h2rope_config.model
        data_cfg = h2rope_config.data
        training_cfg = h2rope_config.training
        
        # 基础配置参数
        base_params = {
            'd_model': model_cfg.hidden_size,
            'num_heads': model_cfg.num_attention_heads,
            'num_layers': model_cfg.num_layers,
            'intermediate_size': model_cfg.intermediate_size,
            'max_seq_len': model_cfg.max_sequence_length,
            'vocab_size': model_cfg.vocab_size or 30522,
            'dropout': training_cfg.dropout,
            'attention_dropout': training_cfg.attention_dropout,
            'use_flash_attention': model_cfg.use_flash_attention,
            'use_gradient_checkpointing': model_cfg.use_gradient_checkpointing,
            'layer_norm_eps': 1e-5,
            'initializer_range': 0.02
        }
        
        # 位置编码配置转换
        rope_config = ConfigConverter._convert_h2rope_position_encoding(model_cfg.position_encoding)
        base_params['rope_config'] = rope_config
        
        # 确定位置编码类型
        position_encoding_type = ConfigConverter._determine_position_encoding_type(
            model_cfg.position_encoding, data_cfg.dataset_type
        )
        base_params['position_encoding_type'] = position_encoding_type
        
        # 数据相关配置
        if hasattr(data_cfg, 'image_size'):
            base_params['image_size'] = data_cfg.image_size
        if hasattr(data_cfg, 'max_text_length'):
            base_params['max_text_len'] = data_cfg.max_text_length
        
        # 配置验证（添加安全检查）
        validation_warnings = ConfigConverter._validate_converted_config(base_params)
        if validation_warnings:
            for warning in validation_warnings:
                warnings.warn(f"配置转换警告: {warning}")
        
        # 添加语义标准化信息
        semantic_validation = standardized_config.get('_semantic_validation', {}).get('config_integration', {})
        if semantic_validation.get('warnings'):
            for warning in semantic_validation['warnings']:
                warnings.warn(f"语义标准化警告: {warning}")
            
        return {
            'base_params': base_params,
            'model_config': model_cfg,
            'data_config': data_cfg,
            'training_config': training_cfg,
            'validation_warnings': validation_warnings,  # 添加验证结果
            'semantic_validation': semantic_validation,   # 添加语义验证结果
            'standardized_config': standardized_config    # 添加标准化配置
        }
    
    @staticmethod
    def _convert_h2rope_position_encoding(h2rope_pe_config: H2RoPEConfig) -> Dict[str, Any]:
        """转换H2-RoPE位置编码配置"""
        # 安全的频率参数转换
        phi_min = ConfigConverter._safe_convert_phi_min(h2rope_pe_config.base_frequency)
        freq_ratio = ConfigConverter._safe_convert_freq_ratio(h2rope_pe_config.frequency_decay_rate)
        
        return {
            # 基础频率参数（修复语义错误）
            'phi_min': phi_min,  # 使用正确的phi_min计算
            'freq_ratio': freq_ratio,  # 使用正确的freq_ratio计算
            'rho_min': phi_min,  # 2D版本使用相同的phi_min
            'rho_ratio': freq_ratio,  # 2D版本使用相同的freq_ratio
            
            # 双曲参数
            'alpha_max': h2rope_pe_config.hyperbolic_alpha_max,
            'alpha_compression': h2rope_pe_config.alpha_compression,
            
            # 可学习性
            'learnable_freq': h2rope_pe_config.text_learnable_freq,
            'learnable_directions': h2rope_pe_config.vision_learnable_freq,
            
            # 2D特定参数
            'direction_init': DirectionInit.UNIFORM if h2rope_pe_config.vision_direction_init == "uniform" else DirectionInit.RANDOM,
            'coordinate_system': CoordinateSystem.UNIT,
            
            # 混合参数（修复语义不清问题）
            'mixing_strategy': MixingStrategy.FIXED,
            'initial_lambda': ConfigConverter._safe_convert_lambda(h2rope_pe_config.text_hybrid_ratio),
            
            # 数值稳定性（添加参数验证）
            'epsilon': max(1e-8, min(h2rope_pe_config.epsilon, 1e-3)),  # 限制epsilon范围
            'gradient_clipping': max(0.1, min(h2rope_pe_config.gradient_clipping, 10.0)),  # 限制梯度裁剪
            'use_cache': True
        }
    
    @staticmethod
    def _determine_position_encoding_type(h2rope_config: H2RoPEConfig, dataset_type: str) -> PositionEncodingType:
        """确定位置编码类型"""
        if dataset_type == "text":
            if h2rope_config.text_rope_type == "h2rope":
                return PositionEncodingType.H2ROPE_1D
            elif h2rope_config.text_rope_type == "hybrid":
                return PositionEncodingType.HYBRID_1D
            else:  # rope
                return PositionEncodingType.CLASSICAL_1D
        
        elif dataset_type == "vision":
            if h2rope_config.vision_rope_type == "h2rope":
                return PositionEncodingType.H2ROPE_2D
            elif h2rope_config.vision_rope_type == "hybrid":
                return PositionEncodingType.HYBRID_2D
            else:  # rope
                return PositionEncodingType.CLASSICAL_2D
        
        elif dataset_type == "multimodal":
            # 多模态默认使用H2-RoPE
            return PositionEncodingType.H2ROPE_1D  # 文本部分，视觉部分在多模态配置中单独设置
        
        else:
            warnings.warn(f"未知的数据集类型: {dataset_type}，使用默认H2-RoPE 1D")
            return PositionEncodingType.H2ROPE_1D
    
    @staticmethod
    def create_text_transformer_config(h2rope_config: H2RoPEExperimentConfig) -> H2TransformerConfig:
        """创建文本Transformer配置"""
        converted = ConfigConverter.h2rope_config_to_model_configs(h2rope_config)
        base_params = converted['base_params']
        
        return H2TransformerConfig(
            vocab_size=base_params['vocab_size'],
            d_model=base_params['d_model'],
            num_layers=base_params['num_layers'],
            num_heads=base_params['num_heads'],
            intermediate_size=base_params['intermediate_size'],
            max_seq_len=base_params['max_seq_len'],
            max_context_len=base_params.get('max_context_len', 32768),
            position_encoding_type=base_params['position_encoding_type'],
            rope_config=base_params['rope_config'],
            hidden_dropout=base_params['dropout'],
            attention_dropout=base_params['attention_dropout'],
            use_flash_attention=base_params['use_flash_attention'],
            use_gradient_checkpointing=base_params['use_gradient_checkpointing'],
            layer_norm_eps=base_params['layer_norm_eps'],
            initializer_range=base_params['initializer_range']
        )
    
    @staticmethod
    def create_vision_transformer_config(h2rope_config: H2RoPEExperimentConfig) -> H2ViTConfig:
        """创建视觉Transformer配置"""
        converted = ConfigConverter.h2rope_config_to_model_configs(h2rope_config)
        base_params = converted['base_params']
        
        return H2ViTConfig(
            image_size=base_params.get('image_size', 224),
            patch_size=base_params.get('patch_size', 16),
            d_model=base_params['d_model'],
            num_layers=base_params['num_layers'],
            num_heads=base_params['num_heads'],
            mlp_ratio=4.0,
            position_encoding_type=base_params['position_encoding_type'],
            rope_config=base_params['rope_config'],
            dropout=base_params['dropout'],
            attention_dropout=base_params['attention_dropout'],
            use_flash_attention=base_params['use_flash_attention'],
            use_gradient_checkpointing=base_params['use_gradient_checkpointing'],
            enable_resolution_extrapolation=True,
            layer_norm_eps=base_params['layer_norm_eps'],
            initializer_range=base_params['initializer_range']
        )
    
    @staticmethod
    def create_multimodal_transformer_config(h2rope_config: H2RoPEExperimentConfig) -> H2MultimodalConfig:
        """创建多模态Transformer配置"""
        converted = ConfigConverter.h2rope_config_to_model_configs(h2rope_config)
        base_params = converted['base_params']
        
        # 创建子配置
        text_config = ConfigConverter.create_text_transformer_config(h2rope_config)
        vision_config = ConfigConverter.create_vision_transformer_config(h2rope_config)
        
        return H2MultimodalConfig(
            d_model=base_params['d_model'],
            max_text_len=base_params.get('max_text_len', 77),
            text_config=text_config,
            vision_config=vision_config,
            fusion_type=MultimodalFusionType.CROSS_ATTENTION,
            num_fusion_layers=4,
            cross_attention_dropout=base_params['attention_dropout'],
            dropout=base_params['dropout'],
            use_flash_attention=base_params['use_flash_attention'],
            use_gradient_checkpointing=base_params['use_gradient_checkpointing'],
            layer_norm_eps=base_params['layer_norm_eps'],
            initializer_range=base_params['initializer_range']
        )


class AutoModelSelector:
    """自动模型选择器"""
    
    @staticmethod
    def select_model_type(h2rope_config: H2RoPEExperimentConfig) -> ModelType:
        """根据配置自动选择模型类型"""
        data_cfg = h2rope_config.data
        experiment_cfg = h2rope_config.experiment
        
        # 根据数据集类型选择
        if data_cfg.dataset_type == "text":
            return ModelType.TEXT_LM
        elif data_cfg.dataset_type == "vision":
            return ModelType.VISION_CLASSIFIER
        elif data_cfg.dataset_type == "multimodal":
            return ModelType.MULTIMODAL
        
        # 根据实验类型选择
        if experiment_cfg.experiment_type == "long_context":
            return ModelType.TEXT_LM
        elif experiment_cfg.experiment_type in ["resolution_extrapolation", "vision_basic"]:
            return ModelType.VISION_CLASSIFIER
        elif experiment_cfg.experiment_type in ["multimodal_alignment", "multimodal_basic"]:
            return ModelType.MULTIMODAL
        
        # 默认选择文本模型
        warnings.warn("无法确定模型类型，使用默认文本语言模型")
        return ModelType.TEXT_LM
    
    @staticmethod
    def select_model_scale(h2rope_config: H2RoPEExperimentConfig) -> ModelScale:
        """根据配置选择模型规模"""
        model_cfg = h2rope_config.model
        
        # 根据hidden_size判断规模
        hidden_size = model_cfg.hidden_size
        
        if hidden_size <= 512:
            return ModelScale.SMALL
        elif hidden_size <= 768:
            return ModelScale.BASE
        elif hidden_size <= 1024:
            return ModelScale.LARGE
        else:
            return ModelScale.LARGE


class BackwardCompatibilityLayer:
    """反向兼容层"""
    
    @staticmethod
    def create_model_from_h2rope_config(h2rope_config: H2RoPEExperimentConfig, 
                                       model_type: Optional[ModelType] = None):
        """
        从H2RoPE配置创建模型（保持接口兼容性）
        
        这个函数作为现有代码的适配器，确保现有的训练脚本无需修改即可使用新模型
        """
        # 自动选择模型类型
        if model_type is None:
            model_type = AutoModelSelector.select_model_type(h2rope_config)
        
        # 自动选择模型规模
        model_scale = AutoModelSelector.select_model_scale(h2rope_config)
        
        # 转换配置
        converted_configs = ConfigConverter.h2rope_config_to_model_configs(h2rope_config)
        
        # 创建模型
        model = H2ModelFactory.create_model(
            model_type=model_type,
            scale=model_scale,
            custom_config=converted_configs['base_params'],
            h2rope_experiment_config=h2rope_config
        )
        
        return model
    
    @staticmethod
    def update_existing_config(h2rope_config: H2RoPEExperimentConfig,
                              **model_updates) -> H2RoPEExperimentConfig:
        """
        更新现有配置以支持新模型特性
        
        Args:
            h2rope_config: 现有配置
            **model_updates: 模型更新参数
            
        Returns:
            更新后的配置
        """
        # 创建配置副本
        updated_config = H2RoPEExperimentConfig(
            model=h2rope_config.model,
            data=h2rope_config.data,
            training=h2rope_config.training,
            evaluation=h2rope_config.evaluation,
            experiment=h2rope_config.experiment
        )
        
        # 应用模型更新
        for key, value in model_updates.items():
            if hasattr(updated_config.model, key):
                setattr(updated_config.model, key, value)
            elif hasattr(updated_config.model.position_encoding, key):
                setattr(updated_config.model.position_encoding, key, value)
        
        return updated_config


class ConfigValidation:
    """配置验证器"""
    
    @staticmethod
    def validate_h2rope_config_compatibility(h2rope_config: H2RoPEExperimentConfig) -> List[str]:
        """验证H2RoPE配置与新模型的兼容性"""
        warnings_list = []
        
        model_cfg = h2rope_config.model
        data_cfg = h2rope_config.data
        
        # 检查必需的参数
        if model_cfg.hidden_size % model_cfg.num_attention_heads != 0:
            warnings_list.append("hidden_size必须能被num_attention_heads整除")
        
        if model_cfg.hidden_size % 2 != 0:
            warnings_list.append("hidden_size必须是偶数（用于H2-RoPE的二维分组）")
        
        # 检查位置编码配置
        pe_config = model_cfg.position_encoding
        if pe_config.hyperbolic_alpha_max <= 0:
            warnings_list.append("hyperbolic_alpha_max必须大于0")
        
        if pe_config.base_frequency <= 0:
            warnings_list.append("base_frequency必须大于0")
        
        # 检查数据配置兼容性
        if data_cfg.dataset_type == "vision":
            if not hasattr(data_cfg, 'image_size'):
                warnings_list.append("视觉任务需要指定image_size")
        
        if data_cfg.dataset_type == "multimodal":
            if not hasattr(data_cfg, 'max_text_length') or not hasattr(data_cfg, 'image_size'):
                warnings_list.append("多模态任务需要指定max_text_length和image_size")
        
        return warnings_list
    
    @staticmethod
    def suggest_config_improvements(h2rope_config: H2RoPEExperimentConfig) -> Dict[str, Any]:
        """建议配置改进"""
        suggestions = {}
        
        model_cfg = h2rope_config.model
        data_cfg = h2rope_config.data
        training_cfg = h2rope_config.training
        
        # 性能优化建议
        if not model_cfg.use_flash_attention:
            suggestions['enable_flash_attention'] = "启用Flash-Attention以提高训练效率"
        
        if model_cfg.max_sequence_length > 8192 and not training_cfg.use_mixed_precision:
            suggestions['enable_mixed_precision'] = "长序列建议启用混合精度训练"
        
        # H2-RoPE特定建议
        pe_config = model_cfg.position_encoding
        if pe_config.text_rope_type == "rope" and data_cfg.dataset_type == "text":
            suggestions['use_h2rope'] = "考虑使用H2-RoPE以获得更好的长程依赖建模"
        
        if pe_config.hyperbolic_alpha_max > 10:
            suggestions['reduce_alpha_max'] = "考虑减小alpha_max以提高数值稳定性"
        
        return suggestions


# 导出主要类和函数
__all__ = [
    'ConfigConverter',
    'AutoModelSelector', 
    'BackwardCompatibilityLayer',
    'ConfigValidation'
]