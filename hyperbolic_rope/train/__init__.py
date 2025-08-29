# 训练模块 - Hyperbolic RoPE研究项目

from .base_trainer import BaseTrainer
from .text_trainer import TextTrainer
from .vision_trainer import VisionTrainer
from .multimodal_trainer import MultimodalTrainer
from .experiment_manager import ExperimentManager

# 导入新的统一训练系统
from .unified_trainer import (
    UniversalTrainer, UnifiedTrainingMode, ModelOutputAdapter,
    create_universal_trainer, migrate_trainer_to_unified
)
from .config_adapter import (
    UniversalConfigAdapter, ConfigPassthroughAdapter, ConfigTransformationError
)
from .trainer_bridge import (
    UniversalTrainerFactory, BatchFormatAdapter, ModelOutputAdapter as BridgeModelOutputAdapter,
    TrainerCompatibilityMode
)

from ..configs.base_config import H2RoPEExperimentConfig
from ..data import DataFactory
import torch
from typing import Optional


def create_trainer(config: H2RoPEExperimentConfig,
                  model: torch.nn.Module,
                  data_factory: DataFactory,
                  device: Optional[torch.device] = None):
    """
    根据配置创建合适的训练器
    
    Args:
        config: 实验配置
        model: 模型
        data_factory: 数据工厂
        device: 设备
        
    Returns:
        对应的训练器实例
    """
    
    dataset_type = config.data.dataset_type.lower()
    
    if dataset_type == 'text':
        return TextTrainer(config, model, data_factory, device)
    elif dataset_type == 'vision':
        return VisionTrainer(config, model, data_factory, device)
    elif dataset_type == 'multimodal':
        return MultimodalTrainer(config, model, data_factory, device)
    else:
        raise ValueError(f"不支持的数据集类型: {dataset_type}")


__all__ = [
    'BaseTrainer',
    'TextTrainer', 
    'VisionTrainer',
    'MultimodalTrainer',
    'ExperimentManager',
    'create_trainer',
    
    # 新的统一训练系统
    'UniversalTrainer', 'UnifiedTrainingMode', 'ModelOutputAdapter',
    'create_universal_trainer', 'migrate_trainer_to_unified',
    'UniversalConfigAdapter', 'ConfigPassthroughAdapter', 'ConfigTransformationError',
    'UniversalTrainerFactory', 'BatchFormatAdapter', 'BridgeModelOutputAdapter',
    'TrainerCompatibilityMode'
]