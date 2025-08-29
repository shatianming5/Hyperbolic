"""
H2-RoPE模型工厂

自动化的模型创建和配置管理：
- 支持多种模型类型的自动创建
- 预设配置和自定义配置
- 消融研究的批量模型生成
- 模型参数统计和分析
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any, List, Union
from enum import Enum
from dataclasses import asdict
import warnings
import json

from .text_transformer import H2TransformerForLM, H2TransformerConfig
from .vision_transformer import H2ViTForClassification, H2ViTConfig
from .multimodal_transformer import H2MultimodalTransformer, H2MultimodalConfig, MultimodalFusionType, PoolingStrategy
from .attention_layers import PositionEncodingType

# 导入配置系统
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))
from configs.base_config import H2RoPEExperimentConfig

# 导入语义标准化系统
from ...configs.semantic_standardization import (
    get_semantic_converter, safe_convert_hybrid_ratio, safe_convert_frequency_params
)


class ModelType(Enum):
    """模型类型枚举"""
    TEXT_LM = "text_lm"                    # 文本语言模型
    VISION_CLASSIFIER = "vision_classifier"  # 视觉分类模型
    MULTIMODAL = "multimodal"              # 多模态模型
    
    # 消融研究变体
    TEXT_LM_NO_ROPE = "text_lm_no_rope"
    TEXT_LM_CLASSICAL_ROPE = "text_lm_classical_rope"
    VISION_NO_ROPE = "vision_no_rope"
    VISION_CLASSICAL_ROPE = "vision_classical_rope"
    MULTIMODAL_TEXT_ONLY = "multimodal_text_only"
    MULTIMODAL_VISION_ONLY = "multimodal_vision_only"


class ModelScale(Enum):
    """模型规模枚举"""
    TINY = "tiny"          # 微型模型（快速实验）
    SMALL = "small"        # 小型模型（标准实验）
    BASE = "base"          # 基础模型（主要实验）
    LARGE = "large"        # 大型模型（性能验证）


class H2ModelFactory:
    """H2-RoPE模型工厂类"""
    
    # 预设配置
    SCALE_CONFIGS = {
        ModelScale.TINY: {
            'd_model': 256,
            'num_layers': 6,
            'num_heads': 4,
            'intermediate_size': 1024,
        },
        ModelScale.SMALL: {
            'd_model': 512,
            'num_layers': 8,
            'num_heads': 8,
            'intermediate_size': 2048,
        },
        ModelScale.BASE: {
            'd_model': 768,
            'num_layers': 12,
            'num_heads': 12,
            'intermediate_size': 3072,
        },
        ModelScale.LARGE: {
            'd_model': 1024,
            'num_layers': 16,
            'num_heads': 16,
            'intermediate_size': 4096,
        }
    }
    
    # 任务特定配置
    TASK_CONFIGS = {
        'long_context': {
            'max_seq_len': 32768,
            'use_kv_cache': True,
            'use_flash_attention': True,
        },
        'vision_extrapolation': {
            'enable_resolution_extrapolation': True,
            'max_extrapolation_factor': 4.0,
        },
        'multimodal_retrieval': {
            'fusion_type': MultimodalFusionType.DUAL_ENCODER,
            'enable_image_text_matching': True,
            'use_learnable_temperature': True,
        },
        'multimodal_vqa': {
            'fusion_type': MultimodalFusionType.CROSS_ATTENTION,
            'num_fusion_layers': 6,
            'enable_text_generation': True,
        }
    }
    
    @classmethod
    def create_model(cls,
                    model_type: Union[ModelType, str],
                    scale: Union[ModelScale, str] = ModelScale.BASE,
                    task_config: Optional[str] = None,
                    custom_config: Optional[Dict[str, Any]] = None,
                    h2rope_experiment_config: Optional[H2RoPEExperimentConfig] = None,
                    **kwargs) -> nn.Module:
        """
        创建H2-RoPE模型
        
        Args:
            model_type: 模型类型
            scale: 模型规模
            task_config: 任务特定配置名称
            custom_config: 自定义配置字典
            h2rope_experiment_config: H2-RoPE实验配置
            **kwargs: 额外的配置参数
        
        Returns:
            创建的模型实例
        """
        # 类型转换
        if isinstance(model_type, str):
            model_type = ModelType(model_type)
        if isinstance(scale, str):
            scale = ModelScale(scale)
        
        # 构建基础配置
        base_config = cls.SCALE_CONFIGS[scale].copy()
        
        # 添加任务特定配置
        if task_config and task_config in cls.TASK_CONFIGS:
            base_config.update(cls.TASK_CONFIGS[task_config])
        
        # 添加自定义配置
        if custom_config:
            base_config.update(custom_config)
        
        # 添加额外参数
        base_config.update(kwargs)
        
        # 从H2RoPE实验配置中提取相关参数
        if h2rope_experiment_config:
            cls._merge_h2rope_config(base_config, h2rope_experiment_config)
        
        # 根据模型类型创建模型
        if model_type == ModelType.TEXT_LM:
            return cls._create_text_model(base_config, PositionEncodingType.H2ROPE_1D)
        
        elif model_type == ModelType.TEXT_LM_NO_ROPE:
            return cls._create_text_model(base_config, PositionEncodingType.NONE, ablation_mode="no_rope")
        
        elif model_type == ModelType.TEXT_LM_CLASSICAL_ROPE:
            return cls._create_text_model(base_config, PositionEncodingType.CLASSICAL_1D, ablation_mode="classical_rope_only")
        
        elif model_type == ModelType.VISION_CLASSIFIER:
            return cls._create_vision_model(base_config, PositionEncodingType.H2ROPE_2D)
        
        elif model_type == ModelType.VISION_NO_ROPE:
            return cls._create_vision_model(base_config, PositionEncodingType.NONE, ablation_mode="no_rope")
        
        elif model_type == ModelType.VISION_CLASSICAL_ROPE:
            return cls._create_vision_model(base_config, PositionEncodingType.CLASSICAL_2D, ablation_mode="classical_rope_only")
        
        elif model_type == ModelType.MULTIMODAL:
            return cls._create_multimodal_model(base_config)
        
        elif model_type == ModelType.MULTIMODAL_TEXT_ONLY:
            return cls._create_multimodal_model(base_config, ablation_mode="text_only")
        
        elif model_type == ModelType.MULTIMODAL_VISION_ONLY:
            return cls._create_multimodal_model(base_config, ablation_mode="vision_only")
        
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")
    
    @classmethod
    def _merge_h2rope_config(cls, base_config: Dict[str, Any], h2rope_config: H2RoPEExperimentConfig):
        """将H2RoPE实验配置合并到基础配置中"""
        # 模型配置
        model_config = h2rope_config.model
        base_config.update({
            'd_model': model_config.hidden_size,
            'num_heads': model_config.num_attention_heads,
            'num_layers': model_config.num_layers,
            'intermediate_size': model_config.intermediate_size,
            'max_seq_len': model_config.max_sequence_length,
            'use_flash_attention': model_config.use_flash_attention,
            'use_gradient_checkpointing': model_config.use_gradient_checkpointing,
        })
        
        # 位置编码配置（使用语义标准化转换）
        rope_config = model_config.position_encoding
        converter = get_semantic_converter()
        
        # 使用标准化的语义转换器
        freq_params = safe_convert_frequency_params(rope_config.frequency_decay_rate)
        
        base_config['rope_config'] = {
            'phi_min': converter.convert_base_freq_to_phi_min(rope_config.base_frequency),
            'freq_ratio': freq_params['freq_ratio'],  # 使用标准化转换
            'alpha_max': rope_config.hyperbolic_alpha_max,
            'alpha_compression': rope_config.alpha_compression,
            'learnable_freq': rope_config.text_learnable_freq,
        }
        
        # 训练配置
        training_config = h2rope_config.training
        base_config.update({
            'dropout': training_config.dropout,
            'attention_dropout': training_config.attention_dropout,
            'use_mixed_precision': training_config.use_mixed_precision,
        })
        
        # 数据配置
        data_config = h2rope_config.data
        base_config.update({
            'vocab_size': 30522,  # 默认值，可以根据tokenizer调整
            'image_size': data_config.image_size if hasattr(data_config, 'image_size') else 224,
        })
    
    @classmethod
    def _safe_get_required_param(cls, config: Dict[str, Any], key: str, param_type: type = None) -> Any:
        """安全获取必需参数"""
        if key not in config:
            raise ValueError(f"缺少必需参数: {key}")
        
        value = config[key]
        if param_type and not isinstance(value, param_type):
            try:
                value = param_type(value)
            except (ValueError, TypeError):
                raise ValueError(f"参数{key}的类型不正确，期望{param_type}，得到{type(value)}")
        
        return value
    
    @classmethod  
    def _validate_model_config(cls, config: Dict[str, Any]) -> List[str]:
        """验证模型配置参数"""
        warnings_list = []
        
        # 检查必需参数
        required_params = ['d_model', 'num_layers', 'num_heads', 'intermediate_size']
        for param in required_params:
            if param not in config:
                warnings_list.append(f"缺少必需参数: {param}")
        
        # 检查参数合理性
        if 'd_model' in config and 'num_heads' in config:
            d_model = config['d_model']
            num_heads = config['num_heads']
            if d_model % num_heads != 0:
                warnings_list.append(f"d_model({d_model})必须能被num_heads({num_heads})整除")
        
        # 检查RoPE配置
        rope_config = config.get('rope_config', {})
        if isinstance(rope_config, dict):
            for key, value in rope_config.items():
                if not isinstance(value, (int, float, str, bool)):
                    warnings_list.append(f"rope_config中的{key}类型不支持: {type(value)}")
        
        return warnings_list
    
    @classmethod
    def _create_text_model(cls,
                          config: Dict[str, Any],
                          position_encoding_type: PositionEncodingType,
                          ablation_mode: str = "none") -> H2TransformerForLM:
        """创建文本模型"""
        # 验证配置参数
        validation_warnings = cls._validate_model_config(config)
        if validation_warnings:
            for warning in validation_warnings:
                warnings.warn(f"文本模型配置警告: {warning}")
        
        # 安全获取必需参数
        try:
            d_model = cls._safe_get_required_param(config, 'd_model', int)
            num_layers = cls._safe_get_required_param(config, 'num_layers', int)
            num_heads = cls._safe_get_required_param(config, 'num_heads', int)
            intermediate_size = cls._safe_get_required_param(config, 'intermediate_size', int)
        except ValueError as e:
            raise ValueError(f"文本模型配置错误: {e}")
        
        # 安全处理rope_config
        rope_config = config.get('rope_config', {})
        if not isinstance(rope_config, dict):
            warnings.warn(f"rope_config应该是字典类型，得到{type(rope_config)}，使用空字典")
            rope_config = {}
        
        text_config = H2TransformerConfig(
            vocab_size=config.get('vocab_size', 30522),
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            intermediate_size=intermediate_size,
            max_seq_len=config.get('max_seq_len', 2048),
            max_context_len=config.get('max_context_len', 32768),
            position_encoding_type=position_encoding_type,
            rope_config=rope_config,
            hidden_dropout=max(0.0, min(config.get('dropout', 0.1), 0.9)),  # 限制范围
            attention_dropout=max(0.0, min(config.get('attention_dropout', 0.1), 0.9)),
            use_flash_attention=config.get('use_flash_attention', True),
            use_gradient_checkpointing=config.get('use_gradient_checkpointing', False),
            use_kv_cache=config.get('use_kv_cache', False),
            ablation_mode=ablation_mode,
            debug_mode=config.get('debug_mode', False),
            profile_performance=config.get('profile_performance', False)
        )
        
        return H2TransformerForLM(text_config)
    
    @classmethod
    def _create_vision_model(cls,
                           config: Dict[str, Any],
                           position_encoding_type: PositionEncodingType,
                           ablation_mode: str = "none") -> H2ViTForClassification:
        """创建视觉模型"""
        vision_config = H2ViTConfig(
            image_size=config.get('image_size', 224),
            patch_size=config.get('patch_size', 16),
            in_channels=config.get('in_channels', 3),
            d_model=config['d_model'],
            num_layers=config['num_layers'],
            num_heads=config['num_heads'],
            mlp_ratio=config.get('mlp_ratio', 4.0),
            position_encoding_type=position_encoding_type,
            rope_config=config.get('rope_config', {}),
            dropout=config.get('dropout', 0.1),
            attention_dropout=config.get('attention_dropout', 0.1),
            num_classes=config.get('num_classes', 1000),
            use_flash_attention=config.get('use_flash_attention', True),
            use_gradient_checkpointing=config.get('use_gradient_checkpointing', False),
            enable_resolution_extrapolation=config.get('enable_resolution_extrapolation', True),
            max_extrapolation_factor=config.get('max_extrapolation_factor', 4.0),
            ablation_mode=ablation_mode,
            debug_mode=config.get('debug_mode', False),
            profile_performance=config.get('profile_performance', False)
        )
        
        return H2ViTForClassification(vision_config)
    
    @classmethod
    def _create_multimodal_model(cls,
                               config: Dict[str, Any],
                               ablation_mode: str = "none") -> H2MultimodalTransformer:
        """创建多模态模型"""
        # 文本编码器配置
        text_config = H2TransformerConfig(
            vocab_size=config.get('vocab_size', 30522),
            d_model=config['d_model'],
            num_layers=config.get('text_num_layers', config['num_layers'] // 2),
            num_heads=config['num_heads'],
            intermediate_size=config['intermediate_size'],
            max_seq_len=config.get('max_text_len', 77),
            position_encoding_type=PositionEncodingType.H2ROPE_1D,
            rope_config=config.get('rope_config', {}),
            use_flash_attention=config.get('use_flash_attention', True),
            debug_mode=config.get('debug_mode', False)
        )
        
        # 视觉编码器配置
        vision_config = H2ViTConfig(
            image_size=config.get('image_size', 224),
            patch_size=config.get('patch_size', 16),
            d_model=config['d_model'],
            num_layers=config.get('vision_num_layers', config['num_layers'] // 2),
            num_heads=config['num_heads'],
            mlp_ratio=config.get('mlp_ratio', 4.0),
            position_encoding_type=PositionEncodingType.H2ROPE_2D,
            rope_config=config.get('rope_config', {}),
            num_classes=0,  # 不使用分类头
            use_flash_attention=config.get('use_flash_attention', True),
            debug_mode=config.get('debug_mode', False)
        )
        
        # 多模态配置
        multimodal_config = H2MultimodalConfig(
            d_model=config['d_model'],
            max_text_len=config.get('max_text_len', 77),
            max_image_patches=config.get('max_image_patches', 196),
            text_config=text_config,
            vision_config=vision_config,
            fusion_type=config.get('fusion_type', MultimodalFusionType.CROSS_ATTENTION),
            num_fusion_layers=config.get('num_fusion_layers', 4),
            cross_attention_dropout=config.get('attention_dropout', 0.1),
            text_projection_dim=config.get('text_projection_dim'),
            vision_projection_dim=config.get('vision_projection_dim'),
            text_pooling=config.get('text_pooling', PoolingStrategy.CLS_TOKEN),
            vision_pooling=config.get('vision_pooling', PoolingStrategy.CLS_TOKEN),
            num_classes=config.get('num_classes'),
            enable_text_generation=config.get('enable_text_generation', False),
            enable_image_text_matching=config.get('enable_image_text_matching', True),
            temperature=config.get('temperature', 0.07),
            use_learnable_temperature=config.get('use_learnable_temperature', False),
            dropout=config.get('dropout', 0.1),
            use_gradient_checkpointing=config.get('use_gradient_checkpointing', False),
            use_flash_attention=config.get('use_flash_attention', True),
            ablation_mode=ablation_mode,
            debug_mode=config.get('debug_mode', False),
            profile_performance=config.get('profile_performance', False)
        )
        
        return H2MultimodalTransformer(multimodal_config)
    
    @classmethod
    def create_ablation_models(cls,
                             base_model_type: Union[ModelType, str],
                             scale: Union[ModelScale, str] = ModelScale.BASE,
                             custom_config: Optional[Dict[str, Any]] = None) -> Dict[str, nn.Module]:
        """
        创建消融研究的所有变体模型
        
        Args:
            base_model_type: 基础模型类型
            scale: 模型规模
            custom_config: 自定义配置
        
        Returns:
            消融模型字典
        """
        if isinstance(base_model_type, str):
            base_model_type = ModelType(base_model_type)
        
        models = {}
        
        if base_model_type == ModelType.TEXT_LM:
            # 文本模型消融
            models['h2rope'] = cls.create_model(ModelType.TEXT_LM, scale, custom_config=custom_config)
            models['no_rope'] = cls.create_model(ModelType.TEXT_LM_NO_ROPE, scale, custom_config=custom_config)
            models['classical_rope'] = cls.create_model(ModelType.TEXT_LM_CLASSICAL_ROPE, scale, custom_config=custom_config)
        
        elif base_model_type == ModelType.VISION_CLASSIFIER:
            # 视觉模型消融
            models['h2rope'] = cls.create_model(ModelType.VISION_CLASSIFIER, scale, custom_config=custom_config)
            models['no_rope'] = cls.create_model(ModelType.VISION_NO_ROPE, scale, custom_config=custom_config)
            models['classical_rope'] = cls.create_model(ModelType.VISION_CLASSICAL_ROPE, scale, custom_config=custom_config)
        
        elif base_model_type == ModelType.MULTIMODAL:
            # 多模态模型消融
            models['full_multimodal'] = cls.create_model(ModelType.MULTIMODAL, scale, custom_config=custom_config)
            models['text_only'] = cls.create_model(ModelType.MULTIMODAL_TEXT_ONLY, scale, custom_config=custom_config)
            models['vision_only'] = cls.create_model(ModelType.MULTIMODAL_VISION_ONLY, scale, custom_config=custom_config)
        
        return models
    
    @classmethod
    def create_scale_comparison_models(cls,
                                     model_type: Union[ModelType, str],
                                     custom_config: Optional[Dict[str, Any]] = None) -> Dict[str, nn.Module]:
        """
        创建不同规模的对比模型
        
        Args:
            model_type: 模型类型
            custom_config: 自定义配置
        
        Returns:
            不同规模的模型字典
        """
        if isinstance(model_type, str):
            model_type = ModelType(model_type)
        
        models = {}
        
        for scale in ModelScale:
            try:
                models[scale.value] = cls.create_model(
                    model_type, 
                    scale, 
                    custom_config=custom_config
                )
            except Exception as e:
                warnings.warn(f"创建{scale.value}规模模型失败: {e}")
        
        return models
    
    @classmethod
    def analyze_model(cls, model: nn.Module) -> Dict[str, Any]:
        """
        分析模型结构和参数
        
        Args:
            model: 要分析的模型
        
        Returns:
            模型分析结果
        """
        analysis = {}
        
        # 参数统计
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        analysis['parameters'] = {
            'total': total_params,
            'trainable': trainable_params,
            'frozen': total_params - trainable_params,
            'total_mb': total_params * 4 / (1024 ** 2),  # 假设float32
        }
        
        # 模块统计
        module_counts = {}
        for name, module in model.named_modules():
            module_type = type(module).__name__
            module_counts[module_type] = module_counts.get(module_type, 0) + 1
        
        analysis['modules'] = module_counts
        
        # 特定组件分析
        if hasattr(model, 'config'):
            config = model.config
            analysis['config'] = {
                'd_model': getattr(config, 'd_model', None),
                'num_layers': getattr(config, 'num_layers', None),
                'num_heads': getattr(config, 'num_heads', None),
                'position_encoding_type': getattr(config, 'position_encoding_type', None),
            }
        
        # H2-RoPE特定信息
        h2rope_components = []
        for name, module in model.named_modules():
            if 'h2rope' in name.lower() or 'hyperbolic' in name.lower():
                h2rope_components.append(name)
        
        analysis['h2rope_components'] = h2rope_components
        
        return analysis
    
    @classmethod
    def save_model_config(cls, model: nn.Module, filepath: str):
        """保存模型配置到文件"""
        analysis = cls.analyze_model(model)
        
        # 提取可序列化的配置
        if hasattr(model, 'config'):
            if hasattr(model.config, 'to_dict'):
                config_dict = model.config.to_dict()
            else:
                config_dict = asdict(model.config) if hasattr(model.config, '__dataclass_fields__') else {}
        else:
            config_dict = {}
        
        save_data = {
            'model_analysis': analysis,
            'model_config': config_dict,
            'model_type': type(model).__name__
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False, default=str)
    
    @classmethod
    def load_model_from_config(cls, filepath: str) -> nn.Module:
        """从配置文件加载模型"""
        with open(filepath, 'r', encoding='utf-8') as f:
            save_data = json.load(f)
        
        model_type = save_data['model_type']
        config_dict = save_data['model_config']
        
        # 根据模型类型重建模型
        if model_type == 'H2TransformerForLM':
            config = H2TransformerConfig(**config_dict)
            return H2TransformerForLM(config)
        elif model_type == 'H2ViTForClassification':
            config = H2ViTConfig(**config_dict)
            return H2ViTForClassification(config)
        elif model_type == 'H2MultimodalTransformer':
            config = H2MultimodalConfig(**config_dict)
            return H2MultimodalTransformer(config)
        else:
            raise ValueError(f"不支持的模型类型: {model_type}")


# 便捷函数
def create_h2_model(model_type: Union[ModelType, str],
                   scale: Union[ModelScale, str] = ModelScale.BASE,
                   **kwargs) -> nn.Module:
    """便捷的模型创建函数"""
    return H2ModelFactory.create_model(model_type, scale, **kwargs)


def create_ablation_suite(base_model_type: Union[ModelType, str],
                         scale: Union[ModelScale, str] = ModelScale.BASE,
                         **kwargs) -> Dict[str, nn.Module]:
    """便捷的消融研究套件创建函数"""
    return H2ModelFactory.create_ablation_models(base_model_type, scale, **kwargs)