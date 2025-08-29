"""
训练器桥接层

解决BaseTrainer与新模型架构之间的接口不匹配问题：
- 适配不同的批数据格式
- 桥接配置系统
- 统一训练接口
- 保持向后兼容性
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Union, List, Protocol
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass

# 导入现有组件
from .base_trainer import BaseTrainer
from ..configs.base_config import H2RoPEExperimentConfig
from ..data.data_factory import DataFactory
from ..data.data_adapter import StandardBatch, DataAdapter, adapt_data_factory_output

# 导入新模型组件
from ..models.config_integration import ConfigConverter, BackwardCompatibilityLayer


class TrainerInterface(Protocol):
    """训练器接口协议"""
    
    def train_step(self, batch: Any) -> Dict[str, float]:
        """训练步骤接口"""
        ...
    
    def compute_loss(self, outputs: Any, batch: Any) -> torch.Tensor:
        """损失计算接口"""
        ...
    
    def evaluate(self) -> Dict[str, float]:
        """评估接口"""
        ...


@dataclass
class TrainingContext:
    """训练上下文信息"""
    model_type: str
    data_modality: str
    batch_format: str
    device: torch.device


class BatchFormatAdapter:
    """批数据格式适配器"""
    
    @staticmethod
    def adapt_batch_for_model(batch: Any, model_type: str, device: torch.device) -> Dict[str, Any]:
        """
        为特定模型类型适配批数据格式
        
        Args:
            batch: 原始批数据
            model_type: 模型类型 ("text", "vision", "multimodal")
            device: 目标设备
            
        Returns:
            适配后的批数据
        """
        if isinstance(batch, StandardBatch):
            return BatchFormatAdapter._adapt_standard_batch(batch, model_type, device)
        elif isinstance(batch, dict):
            return BatchFormatAdapter._adapt_dict_batch(batch, model_type, device)
        else:
            raise ValueError(f"不支持的批数据类型: {type(batch)}")
    
    @staticmethod
    def _adapt_standard_batch(batch: StandardBatch, model_type: str, device: torch.device) -> Dict[str, Any]:
        """适配StandardBatch格式"""
        adapted_batch = {}
        
        # 移动到目标设备的辅助函数
        def to_device(tensor):
            if isinstance(tensor, torch.Tensor):
                return tensor.to(device)
            return tensor
        
        if model_type == "text":
            # 文本模型期望的格式
            if 'input_ids' in batch:
                adapted_batch['input_ids'] = to_device(batch['input_ids'])
            if 'attention_mask' in batch:
                adapted_batch['attention_mask'] = to_device(batch['attention_mask'])
            if 'token_type_ids' in batch:
                adapted_batch['token_type_ids'] = to_device(batch['token_type_ids'])
        
        elif model_type == "vision":
            # 视觉模型期望的格式
            if 'pixel_values' in batch:
                adapted_batch['pixel_values'] = to_device(batch['pixel_values'])
        
        elif model_type == "multimodal":
            # 多模态模型期望的格式（包含文本和视觉字段）
            for field in ['input_ids', 'attention_mask', 'pixel_values']:
                if field in batch:
                    adapted_batch[field] = to_device(batch[field])
        
        # 通用字段
        if 'labels' in batch:
            adapted_batch['labels'] = to_device(batch['labels'])
        
        # 添加元数据
        if 'metadata' in batch:
            adapted_batch['metadata'] = batch['metadata']
        
        return adapted_batch
    
    @staticmethod
    def _adapt_dict_batch(batch: dict, model_type: str, device: torch.device) -> Dict[str, Any]:
        """适配普通字典格式的批数据"""
        adapted_batch = {}
        
        # 移动到目标设备
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                adapted_batch[key] = value.to(device)
            else:
                adapted_batch[key] = value
        
        return adapted_batch


class ModelOutputAdapter:
    """模型输出适配器"""
    
    @staticmethod
    def adapt_model_outputs(outputs: Any, model_type: str) -> Dict[str, Any]:
        """
        适配不同模型的输出格式
        
        Args:
            outputs: 模型原始输出
            model_type: 模型类型
            
        Returns:
            标准化的输出字典
        """
        if isinstance(outputs, dict):
            # 如果已经是字典格式，直接返回
            return outputs
        
        elif hasattr(outputs, 'logits'):
            # transformers风格的输出
            result = {'logits': outputs.logits}
            
            if hasattr(outputs, 'loss') and outputs.loss is not None:
                result['loss'] = outputs.loss
            
            if hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
                result['hidden_states'] = outputs.hidden_states
            
            if hasattr(outputs, 'attentions') and outputs.attentions is not None:
                result['attentions'] = outputs.attentions
            
            return result
        
        elif isinstance(outputs, torch.Tensor):
            # 单个tensor输出
            return {'logits': outputs}
        
        else:
            # 其他类型，尝试转换为字典
            warnings.warn(f"未知的模型输出类型: {type(outputs)}")
            return {'raw_outputs': outputs}


class TrainerBridge:
    """
    训练器桥接层
    
    解决BaseTrainer与新模型架构之间的接口兼容性问题
    """
    
    def __init__(self, 
                 base_trainer: BaseTrainer,
                 model_type: str,
                 use_data_adapter: bool = True):
        self.base_trainer = base_trainer
        self.model_type = model_type
        self.use_data_adapter = use_data_adapter
        
        # 初始化适配器
        self.batch_adapter = BatchFormatAdapter()
        self.output_adapter = ModelOutputAdapter()
        
        if use_data_adapter:
            self.data_adapter = DataAdapter()
        
        # 确定训练上下文
        self.training_context = self._determine_training_context()
    
    def _determine_training_context(self) -> TrainingContext:
        """确定训练上下文"""
        # 从配置中推断模态类型
        data_modality = "unknown"
        if hasattr(self.base_trainer.config, 'data'):
            dataset_type = getattr(self.base_trainer.config.data, 'dataset_type', 'text')
            if dataset_type == "text":
                data_modality = "text"
            elif dataset_type == "vision":
                data_modality = "vision"
            elif dataset_type == "multimodal":
                data_modality = "multimodal"
        
        return TrainingContext(
            model_type=self.model_type,
            data_modality=data_modality,
            batch_format="standard",
            device=self.base_trainer.device
        )
    
    def setup_data_loaders(self):
        """设置数据加载器（使用适配器）"""
        if not self.use_data_adapter:
            return
        
        # 获取原始数据加载器
        experiment_config = self.base_trainer.config
        
        # 构建数据集配置
        dataset_configs = [{
            'name': getattr(experiment_config.data, 'dataset_name', 'default'),
            'type': getattr(experiment_config.data, 'dataset_type', 'text')
        }]
        
        try:
            # 使用DataFactory创建数据加载器
            train_dataloaders = self.base_trainer.data_factory.create_dataloader_for_experiment(
                experiment_type=experiment_config.experiment.experiment_type,
                dataset_configs=dataset_configs,
                split='train'
            )
            
            eval_dataloaders = self.base_trainer.data_factory.create_dataloader_for_experiment(
                experiment_type=experiment_config.experiment.experiment_type,
                dataset_configs=dataset_configs,
                split='validation'
            )
            
            # 使用适配器转换
            self.base_trainer.train_dataloader = adapt_data_factory_output(
                train_dataloaders, 
                target_modality=self.training_context.data_modality
            )
            
            self.base_trainer.eval_dataloader = adapt_data_factory_output(
                eval_dataloaders,
                target_modality=self.training_context.data_modality
            )
            
        except Exception as e:
            warnings.warn(f"数据加载器设置失败: {e}")
    
    def adapted_train_step(self, batch: Any) -> Dict[str, float]:
        """适配的训练步骤"""
        # 适配批数据格式
        adapted_batch = self.batch_adapter.adapt_batch_for_model(
            batch, 
            self.model_type, 
            self.training_context.device
        )
        
        # 调用原始训练步骤
        return self.base_trainer.train_step(adapted_batch)
    
    def adapted_compute_loss(self, outputs: Any, batch: Any) -> torch.Tensor:
        """适配的损失计算"""
        # 适配输出格式
        adapted_outputs = self.output_adapter.adapt_model_outputs(outputs, self.model_type)
        
        # 适配批数据格式
        adapted_batch = self.batch_adapter.adapt_batch_for_model(
            batch,
            self.model_type,
            self.training_context.device
        )
        
        # 调用原始损失计算
        return self.base_trainer.compute_loss(adapted_outputs, adapted_batch)
    
    def setup_model_with_config(self, h2rope_config: H2RoPEExperimentConfig):
        """使用配置集成层设置模型"""
        try:
            # 使用反向兼容层创建模型
            new_model = BackwardCompatibilityLayer.create_model_from_h2rope_config(h2rope_config)
            
            # 替换原有模型
            self.base_trainer.model = new_model
            self.base_trainer.model.to(self.base_trainer.device)
            
            # 重新设置训练组件
            self.base_trainer._setup_training_components()
            
        except Exception as e:
            warnings.warn(f"模型设置失败: {e}")
    
    def run_training_with_adaptation(self):
        """运行适配的训练流程"""
        # 设置数据加载器
        self.setup_data_loaders()
        
        # 获取原始训练循环方法
        original_train_epoch = self.base_trainer.train_epoch
        original_train_step = self.base_trainer.train_step
        original_compute_loss = self.base_trainer.compute_loss
        
        # 替换为适配版本
        self.base_trainer.train_step = self.adapted_train_step
        self.base_trainer.compute_loss = self.adapted_compute_loss
        
        try:
            # 运行训练
            return self.base_trainer.train()
        finally:
            # 恢复原始方法
            self.base_trainer.train_step = original_train_step
            self.base_trainer.compute_loss = original_compute_loss


class UniversalTrainerFactory:
    """通用训练器工厂"""
    
    @staticmethod
    def create_bridged_trainer(h2rope_config: H2RoPEExperimentConfig,
                              model_type: str = "auto",
                              trainer_class: type = BaseTrainer) -> TrainerBridge:
        """
        创建桥接的训练器
        
        Args:
            h2rope_config: H2-RoPE实验配置
            model_type: 模型类型，"auto"表示自动推断
            trainer_class: 基础训练器类
            
        Returns:
            桥接后的训练器
        """
        # 自动推断模型类型
        if model_type == "auto":
            dataset_type = getattr(h2rope_config.data, 'dataset_type', 'text')
            if dataset_type == "text":
                model_type = "text"
            elif dataset_type == "vision":  
                model_type = "vision"
            elif dataset_type == "multimodal":
                model_type = "multimodal"
            else:
                model_type = "text"  # 默认
        
        # 创建数据工厂
        data_factory_config = {
            'data_paths': {},
            'batch_size': getattr(h2rope_config.data, 'batch_size', 32)
        }
        data_factory = DataFactory(data_factory_config)
        
        # 创建基础模型（使用配置集成）
        model = BackwardCompatibilityLayer.create_model_from_h2rope_config(h2rope_config)
        
        # 创建基础训练器
        base_trainer = trainer_class(
            config=h2rope_config,
            model=model,
            data_factory=data_factory
        )
        
        # 创建桥接器
        bridge = TrainerBridge(
            base_trainer=base_trainer,
            model_type=model_type,
            use_data_adapter=True
        )
        
        return bridge


# 导出
__all__ = [
    'TrainerInterface',
    'TrainingContext',
    'BatchFormatAdapter',
    'ModelOutputAdapter', 
    'TrainerBridge',
    'UniversalTrainerFactory'
]