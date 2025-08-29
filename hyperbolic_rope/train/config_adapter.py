"""
配置传递适配器
解决ExperimentManager配置传递链中的类型不一致问题：
- 安全的配置类型转换
- 信息保持和验证
- 统一的配置接口
- 向后兼容性保证
"""

import warnings
from typing import Dict, Any, Optional, Union, List
from copy import deepcopy
import json

from ..configs.base_config import H2RoPEExperimentConfig


class ConfigTransformationError(Exception):
    """配置转换异常"""
    pass


class ConfigPassthroughAdapter:
    """
    配置传递适配器
    
    解决配置在ExperimentManager → DataFactory → ModelFactory → Trainer
    传递链中的类型不一致和信息丢失问题
    """
    
    @staticmethod
    def safe_to_dict(config: H2RoPEExperimentConfig, 
                     preserve_methods: bool = True) -> Dict[str, Any]:
        """
        安全地将配置对象转换为字典，保持信息完整性
        
        Args:
            config: H2RoPE实验配置对象
            preserve_methods: 是否保存方法引用以便恢复
            
        Returns:
            转换后的字典，包含恢复信息
        """
        try:
            # 基础转换
            config_dict = config.to_dict()
            
            # 添加元信息用于恢复
            config_dict['_adapter_meta'] = {
                'original_type': type(config).__name__,
                'has_validation': hasattr(config, 'validate'),
                'conversion_timestamp': str(config.create_experiment_name()),
                'preserve_methods': preserve_methods
            }
            
            # 如果需要保持方法，添加方法引用
            if preserve_methods:
                config_dict['_adapter_meta']['validation_warnings'] = []
                if hasattr(config, 'validate'):
                    try:
                        validation_result = config.validate()
                        config_dict['_adapter_meta']['validation_warnings'] = validation_result
                    except Exception as e:
                        warnings.warn(f"配置验证失败: {e}")
                        config_dict['_adapter_meta']['validation_warnings'] = [f"验证异常: {e}"]
            
            return config_dict
            
        except Exception as e:
            raise ConfigTransformationError(f"配置转字典失败: {e}")
    
    @staticmethod
    def safe_from_dict(config_dict: Dict[str, Any]) -> H2RoPEExperimentConfig:
        """
        安全地从字典恢复配置对象
        
        Args:
            config_dict: 包含适配器元信息的配置字典
            
        Returns:
            恢复的配置对象
        """
        try:
            # 检查是否有适配器元信息
            adapter_meta = config_dict.get('_adapter_meta', {})
            
            # 创建干净的配置字典（移除元信息）
            clean_dict = {k: v for k, v in config_dict.items() 
                         if not k.startswith('_adapter_')}
            
            # 恢复配置对象
            config = H2RoPEExperimentConfig.from_dict(clean_dict)
            
            # 如果有验证警告，重新报告
            validation_warnings = adapter_meta.get('validation_warnings', [])
            if validation_warnings:
                for warning in validation_warnings:
                    warnings.warn(f"恢复的配置警告: {warning}")
            
            return config
            
        except Exception as e:
            raise ConfigTransformationError(f"字典转配置失败: {e}")
    
    @staticmethod
    def create_data_factory_config(config: H2RoPEExperimentConfig) -> Dict[str, Any]:
        """
        为DataFactory创建专用配置字典
        
        Args:
            config: 实验配置对象
            
        Returns:
            DataFactory专用配置
        """
        try:
            # 获取数据相关配置
            data_config = config.data.to_dict()
            
            # 添加必要的全局参数
            data_config.update({
                'experiment_name': config.create_experiment_name(),
                'output_dir': config.experiment.output_dir,
                'seed': config.experiment.seed,
                'device': config.experiment.device
            })
            
            # 数据工厂特定的适配
            data_config['_factory_type'] = 'data'
            
            return data_config
            
        except Exception as e:
            raise ConfigTransformationError(f"DataFactory配置创建失败: {e}")
    
    @staticmethod
    def create_trainer_config_bridge(config: H2RoPEExperimentConfig,
                                   data_factory_config: Dict[str, Any]) -> H2RoPEExperimentConfig:
        """
        为训练器创建配置桥接，整合数据工厂的配置变更
        
        Args:
            config: 原始实验配置
            data_factory_config: 数据工厂使用的配置
            
        Returns:
            整合后的训练器配置
        """
        try:
            # 深拷贝避免修改原配置
            trainer_config = deepcopy(config)
            
            # 整合数据工厂可能修改的参数
            if 'actual_batch_size' in data_factory_config:
                trainer_config.training.batch_size = data_factory_config['actual_batch_size']
            
            if 'actual_max_length' in data_factory_config:
                trainer_config.data.max_text_length = data_factory_config['actual_max_length']
            
            # 添加桥接元信息
            trainer_config._bridge_info = {
                'adapted_from_data_factory': True,
                'original_config_id': id(config)
            }
            
            return trainer_config
            
        except Exception as e:
            raise ConfigTransformationError(f"训练器配置桥接失败: {e}")


class UniversalConfigAdapter:
    """
    通用配置适配器
    为不同组件提供统一的配置接口
    """
    
    def __init__(self, base_config: H2RoPEExperimentConfig):
        self.base_config = base_config
        self._transformed_configs = {}
    
    def for_data_factory(self) -> Dict[str, Any]:
        """为DataFactory提供配置"""
        if 'data_factory' not in self._transformed_configs:
            self._transformed_configs['data_factory'] = \
                ConfigPassthroughAdapter.create_data_factory_config(self.base_config)
        return self._transformed_configs['data_factory']
    
    def for_model_factory(self) -> H2RoPEExperimentConfig:
        """为ModelFactory提供配置（保持原始类型）"""
        return self.base_config
    
    def for_trainer(self, data_factory_config: Optional[Dict[str, Any]] = None) -> H2RoPEExperimentConfig:
        """为训练器提供配置"""
        if data_factory_config is None:
            data_factory_config = self.for_data_factory()
        
        config_key = f"trainer_{id(data_factory_config)}"
        if config_key not in self._transformed_configs:
            self._transformed_configs[config_key] = \
                ConfigPassthroughAdapter.create_trainer_config_bridge(
                    self.base_config, data_factory_config)
        
        return self._transformed_configs[config_key]
    
    def validate_all_configs(self) -> List[str]:
        """验证所有转换后的配置"""
        all_warnings = []
        
        # 验证基础配置
        try:
            base_warnings = self.base_config.validate()
            all_warnings.extend([f"基础配置: {w}" for w in base_warnings])
        except Exception as e:
            all_warnings.append(f"基础配置验证失败: {e}")
        
        # 验证转换后的配置
        for config_type, config in self._transformed_configs.items():
            try:
                if isinstance(config, H2RoPEExperimentConfig):
                    warnings = config.validate()
                    all_warnings.extend([f"{config_type}: {w}" for w in warnings])
                elif isinstance(config, dict):
                    # 基础字典验证
                    required_keys = ['dataset_type', 'data_path']
                    missing_keys = [k for k in required_keys if k not in config]
                    if missing_keys:
                        all_warnings.append(f"{config_type}缺少必需键: {missing_keys}")
            except Exception as e:
                all_warnings.append(f"{config_type}验证失败: {e}")
        
        return all_warnings