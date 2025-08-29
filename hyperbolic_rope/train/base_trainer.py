"""
基础训练器类

为H2-RoPE研究提供统一的训练框架：
- 与data模块深度集成
- 支持多种模型类型（文本、视觉、多模态）
- 完整的训练生命周期管理
- 自动化的评估和检查点保存
"""

import os
import sys
import time
import math
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from typing import Dict, Any, Optional, List, Union, Tuple, Callable
from pathlib import Path
import logging
from abc import ABC, abstractmethod
import warnings

# 导入项目模块
sys.path.append(str(Path(__file__).parent.parent))
from data import DataFactory
from utils.logging_utils import ExperimentLogger, ProgressTracker
from utils.metrics.evaluation_metrics import MetricAggregator
from configs.base_config import H2RoPEExperimentConfig

# 可选依赖
try:
    from transformers import get_scheduler
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    warnings.warn("transformers not available, using basic scheduler")


class BaseTrainer(ABC):
    """基础训练器抽象类"""
    
    def __init__(self, 
                 config: H2RoPEExperimentConfig,
                 model: nn.Module,
                 data_factory: DataFactory,
                 device: Optional[torch.device] = None):
        
        self.config = config
        self.model = model
        self.data_factory = data_factory
        
        # 设备设置
        if device is None:
            device = self._auto_select_device()
        self.device = device
        
        # 日志和监控
        self.logger = self._setup_logger()
        self.experiment_logger = ExperimentLogger(
            experiment_name=config.experiment.experiment_name,
            log_dir=config.experiment.logging_dir,
            use_wandb=config.experiment.use_wandb,
            use_tensorboard=config.experiment.use_tensorboard,
            wandb_project=config.experiment.wandb_project
        )
        
        # 评测器
        self.metric_aggregator = MetricAggregator()
        
        # 训练状态
        self.global_step = 0
        self.current_epoch = 0
        self.best_metric = None
        self.early_stopping_counter = 0
        
        # 训练组件（延迟初始化）
        self.optimizer = None
        self.scheduler = None
        self.scaler = None
        
        # 数据加载器（延迟初始化）
        self.train_dataloader = None
        self.eval_dataloader = None
        
        # 进度跟踪器（训练开始后初始化）
        self.progress_tracker = None
        
        # 初始化基础组件
        self._setup_model()
        self._setup_training_components()
        
    def _auto_select_device(self) -> torch.device:
        """自动选择设备"""
        if self.config.experiment.device != "auto":
            return torch.device(self.config.experiment.device)
        
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    
    def _setup_logger(self) -> logging.Logger:
        """设置日志"""
        logger = logging.getLogger(f"H2RoPE.{self.__class__.__name__}")
        logger.setLevel(getattr(logging, self.config.experiment.logging_level))
        return logger
    
    def _setup_model(self):
        """设置模型"""
        # 移动模型到设备
        self.model.to(self.device)
        
        # 分布式设置
        if self.config.training.distributed:
            self._setup_distributed()
        
        # 记录模型信息
        model_info = self._get_model_info()
        self.experiment_logger.log_model_info(model_info)
        self.logger.info(f"模型已加载到设备: {self.device}")
        
        # 混合精度设置
        if self.config.training.use_mixed_precision:
            self.scaler = GradScaler()
            self.logger.info(f"混合精度训练已启用: {self.config.training.mixed_precision_dtype}")
    
    def _setup_distributed(self):
        """设置分布式训练"""
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        
        # 包装模型
        self.model = nn.parallel.DistributedDataParallel(self.model)
        self.logger.info("分布式训练已启用")
    
    def _setup_training_components(self):
        """设置训练组件"""
        # 优化器
        self.optimizer = self._create_optimizer()
        
        # 学习率调度器（在数据加载器初始化后设置）
        # self.scheduler将在train()方法中初始化
        
        self.logger.info("训练组件已初始化")
    
    def _create_optimizer(self) -> torch.optim.Optimizer:
        """创建优化器"""
        optimizer_name = self.config.training.optimizer.lower()
        
        # 获取可训练参数
        parameters = [p for p in self.model.parameters() if p.requires_grad]
        
        if optimizer_name == "adamw":
            return torch.optim.AdamW(
                parameters,
                lr=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay,
                betas=(self.config.training.beta1, self.config.training.beta2),
                eps=self.config.training.epsilon
            )
        elif optimizer_name == "adam":
            return torch.optim.Adam(
                parameters,
                lr=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay,
                betas=(self.config.training.beta1, self.config.training.beta2),
                eps=self.config.training.epsilon
            )
        elif optimizer_name == "sgd":
            return torch.optim.SGD(
                parameters,
                lr=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay,
                momentum=0.9
            )
        else:
            raise ValueError(f"不支持的优化器: {optimizer_name}")
    
    def _create_scheduler(self, total_steps: int):
        """创建学习率调度器"""
        if not HAS_TRANSFORMERS:
            # 简单的余弦调度器
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, 
                T_max=total_steps,
                eta_min=self.config.training.learning_rate * self.config.training.min_lr_ratio
            )
        
        # 使用transformers的调度器
        scheduler_name = self.config.training.scheduler
        warmup_steps = self.config.training.warmup_steps
        
        if warmup_steps == 0 and self.config.training.warmup_ratio > 0:
            warmup_steps = int(total_steps * self.config.training.warmup_ratio)
        
        return get_scheduler(
            name=scheduler_name,
            optimizer=self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
    
    def _get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        model_info = {
            'model_type': self.config.model.model_type,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'parameter_ratio': trainable_params / total_params if total_params > 0 else 0,
            'device': str(self.device),
            'mixed_precision': self.config.training.use_mixed_precision,
            'distributed': self.config.training.distributed
        }
        
        # 添加位置编码信息
        if hasattr(self.config.model, 'position_encoding'):
            pe_config = self.config.model.position_encoding
            model_info['position_encoding'] = {
                'type': pe_config.text_rope_type,
                'dimension': pe_config.dimension,
                'alpha_max': pe_config.hyperbolic_alpha_max,
                'learnable_freq': pe_config.text_learnable_freq
            }
        
        return model_info
    
    def setup_data(self):
        """设置数据加载器 - 与data模块深度集成"""
        self.logger.info("设置数据加载器...")
        
        # 创建数据集配置
        dataset_configs = self._create_dataset_configs()
        
        # 使用DataFactory创建数据加载器
        dataloaders = self.data_factory.create_dataloader_for_experiment(
            experiment_type=self.config.experiment.experiment_type,
            dataset_configs=dataset_configs,
            split='train'
        )
        
        # 获取训练数据加载器
        dataset_name = self.config.data.dataset_name
        if dataset_name in dataloaders:
            self.train_dataloader = dataloaders[dataset_name]
        else:
            # 使用第一个可用的数据加载器
            self.train_dataloader = next(iter(dataloaders.values()))
        
        # 创建验证数据加载器
        eval_dataloaders = self.data_factory.create_dataloader_for_experiment(
            experiment_type=self.config.experiment.experiment_type,
            dataset_configs=dataset_configs,
            split='validation'
        )
        
        if dataset_name in eval_dataloaders:
            self.eval_dataloader = eval_dataloaders[dataset_name]
        else:
            self.eval_dataloader = next(iter(eval_dataloaders.values()))
        
        # 验证数据管道
        validation_results = self.data_factory.validate_data_pipeline(
            {dataset_name: self.train_dataloader}
        )
        
        if validation_results[dataset_name]['status'] != 'success':
            raise RuntimeError(f"数据管道验证失败: {validation_results}")
        
        # 记录数据信息
        data_info = self._get_data_info()
        self.experiment_logger.log_data_info(data_info)
        
        self.logger.info(f"数据加载器设置完成")
        self.logger.info(f"训练批次数: {len(self.train_dataloader)}")
        if self.eval_dataloader:
            self.logger.info(f"验证批次数: {len(self.eval_dataloader)}")
    
    def _create_dataset_configs(self) -> List[Dict[str, Any]]:
        """创建数据集配置"""
        return [{
            'name': self.config.data.dataset_name,
            'type': self.config.data.dataset_type,
            'batch_size': self.config.data.batch_size,
            'max_length': self.config.data.max_text_length,
            'image_size': self.config.data.image_size,
            'augment': self.config.data.use_augmentation and self.config.experiment.experiment_type != 'ablation'
        }]
    
    def _get_data_info(self) -> Dict[str, Any]:
        """获取数据信息"""
        data_info = {
            'dataset_name': self.config.data.dataset_name,
            'dataset_type': self.config.data.dataset_type,
            'batch_size': self.config.data.batch_size,
            'train_batches': len(self.train_dataloader) if self.train_dataloader else 0,
            'eval_batches': len(self.eval_dataloader) if self.eval_dataloader else 0,
            'effective_batch_size': self.config.get_effective_batch_size(),
            'augmentation': self.config.data.use_augmentation,
            'max_text_length': self.config.data.max_text_length,
            'image_size': self.config.data.image_size
        }
        
        # 计算数据集大小估算
        if self.train_dataloader:
            estimated_dataset_size = len(self.train_dataloader) * self.config.data.batch_size
            data_info['estimated_dataset_size'] = estimated_dataset_size
            
            total_steps = self.config.get_total_steps(estimated_dataset_size)
            data_info['total_training_steps'] = total_steps
        
        return data_info
    
    def train(self):
        """主训练循环"""
        self.logger.info("开始训练...")
        
        # 记录实验配置
        self.experiment_logger.log_config(self.config.to_dict())
        
        # 设置数据（如果还未设置）
        if self.train_dataloader is None:
            self.setup_data()
        
        # 计算总步数并初始化调度器
        estimated_dataset_size = len(self.train_dataloader) * self.config.data.batch_size
        total_steps = self.config.get_total_steps(estimated_dataset_size)
        
        if self.scheduler is None:
            self.scheduler = self._create_scheduler(total_steps)
        
        # 初始化进度跟踪器
        self.progress_tracker = ProgressTracker(
            total_steps=total_steps,
            log_interval=self.config.experiment.log_interval
        )
        
        # 训练前验证
        if self.eval_dataloader and self.config.evaluation.evaluation_strategy == "epoch":
            self.logger.info("执行训练前评估...")
            eval_metrics = self.evaluate()
            self.experiment_logger.log_metrics(eval_metrics, step=0)
        
        try:
            # 主训练循环
            for epoch in range(self.config.training.num_epochs):
                self.current_epoch = epoch
                self.logger.info(f"开始第 {epoch+1}/{self.config.training.num_epochs} 轮训练")
                
                # 训练一个epoch
                train_metrics = self.train_epoch()
                
                # 记录训练指标
                self.experiment_logger.log_metrics(train_metrics, step=self.global_step)
                
                # 评估
                if (self.eval_dataloader and 
                    self.config.evaluation.evaluation_strategy == "epoch"):
                    eval_metrics = self.evaluate()
                    self.experiment_logger.log_metrics(eval_metrics, step=self.global_step)
                    
                    # 检查是否需要保存检查点
                    if self._should_save_checkpoint():
                        self.save_checkpoint(eval_metrics)
                    
                    # 早停检查
                    if self._should_early_stop(eval_metrics):
                        self.logger.info("早停条件满足，训练结束")
                        break
                
                # 检查最大步数
                if (self.config.training.max_steps and 
                    self.global_step >= self.config.training.max_steps):
                    self.logger.info("达到最大训练步数")
                    break
        
        except KeyboardInterrupt:
            self.logger.info("训练被用户中断")
        except Exception as e:
            self.logger.error(f"训练过程中发生错误: {e}")
            self.experiment_logger.log_error(e, "训练循环")
            raise
        
        finally:
            # 清理和保存
            self.logger.info("训练结束，执行清理...")
            self.experiment_logger.close()
    
    def train_epoch(self) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        
        epoch_metrics = {
            'train_loss': 0.0,
            'train_steps': 0,
            'learning_rate': 0.0
        }
        
        for step, batch in enumerate(self.train_dataloader):
            # 训练步骤
            step_metrics = self.train_step(batch)
            
            # 累积指标
            epoch_metrics['train_loss'] += step_metrics['loss']
            epoch_metrics['train_steps'] += 1
            epoch_metrics['learning_rate'] = step_metrics.get('learning_rate', 0.0)
            
            # 更新全局步数
            self.global_step += 1
            
            # 步骤级别的评估
            if (self.config.evaluation.evaluation_strategy == "steps" and
                self.global_step % self.config.evaluation.eval_steps == 0):
                
                eval_metrics = self.evaluate()
                self.experiment_logger.log_metrics(eval_metrics, step=self.global_step)
                
                if self._should_save_checkpoint():
                    self.save_checkpoint(eval_metrics)
            
            # 记录进度
            if self.progress_tracker.should_log():
                progress_info = self.progress_tracker.update()
                current_metrics = {
                    'loss': step_metrics['loss'],
                    'learning_rate': step_metrics.get('learning_rate', 0.0),
                    **{k: v for k, v in progress_info.items() if k in ['steps_per_second', 'remaining_time']}
                }
                self.experiment_logger.log_metrics(current_metrics, step=self.global_step)
                
                self.logger.info(
                    f"{self.progress_tracker.get_progress_string()} | "
                    f"Loss: {step_metrics['loss']:.4f}"
                )
        
        # 计算epoch平均指标
        if epoch_metrics['train_steps'] > 0:
            epoch_metrics['train_loss'] /= epoch_metrics['train_steps']
        
        return epoch_metrics
    
    @abstractmethod
    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """单个训练步骤 - 子类实现"""
        pass
    
    @abstractmethod
    def evaluate(self) -> Dict[str, float]:
        """评估 - 子类实现"""
        pass
    
    @abstractmethod
    def compute_loss(self, outputs: Any, batch: Dict[str, Any]) -> torch.Tensor:
        """计算损失 - 子类实现"""
        pass
    
    def _should_save_checkpoint(self) -> bool:
        """判断是否应该保存检查点"""
        if self.config.training.save_strategy == "no":
            return False
        elif self.config.training.save_strategy == "steps":
            return self.global_step % self.config.training.save_steps == 0
        elif self.config.training.save_strategy == "epoch":
            return True  # epoch结束时调用
        else:
            return False
    
    def _should_early_stop(self, eval_metrics: Dict[str, float]) -> bool:
        """判断是否应该早停"""
        if not self.config.training.early_stopping:
            return False
        
        metric_name = self.config.evaluation.metric_for_best_model
        if metric_name not in eval_metrics:
            return False
        
        current_metric = eval_metrics[metric_name]
        
        if self.best_metric is None:
            self.best_metric = current_metric
            self.early_stopping_counter = 0
            return False
        
        # 判断是否改善
        is_better = (current_metric > self.best_metric if self.config.evaluation.greater_is_better 
                    else current_metric < self.best_metric)
        
        improvement = abs(current_metric - self.best_metric)
        significant_improvement = improvement > self.config.training.early_stopping_threshold
        
        if is_better and significant_improvement:
            self.best_metric = current_metric
            self.early_stopping_counter = 0
        else:
            self.early_stopping_counter += 1
        
        return self.early_stopping_counter >= self.config.training.early_stopping_patience
    
    def save_checkpoint(self, metrics: Optional[Dict[str, float]] = None):
        """保存检查点"""
        checkpoint_dir = Path(self.config.experiment.output_dir) / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint_name = f"checkpoint-{self.global_step}.pt"
        checkpoint_path = checkpoint_dir / checkpoint_name
        
        # 准备检查点数据
        checkpoint_data = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'scaler_state_dict': self.scaler.state_dict() if self.scaler else None,
            'global_step': self.global_step,
            'current_epoch': self.current_epoch,
            'best_metric': self.best_metric,
            'config': self.config.to_dict()
        }
        
        if metrics:
            checkpoint_data['metrics'] = metrics
        
        # 保存检查点
        torch.save(checkpoint_data, checkpoint_path)
        
        # 记录检查点信息
        self.experiment_logger.save_checkpoint_info(str(checkpoint_path), metrics or {})
        
        # 清理旧检查点
        self._cleanup_old_checkpoints(checkpoint_dir)
    
    def _cleanup_old_checkpoints(self, checkpoint_dir: Path):
        """清理旧检查点"""
        if self.config.training.save_total_limit <= 0:
            return
        
        # 获取所有检查点文件
        checkpoints = list(checkpoint_dir.glob("checkpoint-*.pt"))
        
        # 按步数排序
        checkpoints.sort(key=lambda x: int(x.stem.split('-')[1]))
        
        # 删除超出限制的旧检查点
        while len(checkpoints) > self.config.training.save_total_limit:
            old_checkpoint = checkpoints.pop(0)
            old_checkpoint.unlink()
            self.logger.info(f"删除旧检查点: {old_checkpoint}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"检查点文件不存在: {checkpoint_path}")
        
        self.logger.info(f"加载检查点: {checkpoint_path}")
        
        checkpoint_data = torch.load(checkpoint_path, map_location=self.device)
        
        # 加载模型状态
        self.model.load_state_dict(checkpoint_data['model_state_dict'])
        
        # 加载训练状态
        if self.optimizer and 'optimizer_state_dict' in checkpoint_data:
            self.optimizer.load_state_dict(checkpoint_data['optimizer_state_dict'])
        
        if self.scheduler and 'scheduler_state_dict' in checkpoint_data:
            self.scheduler.load_state_dict(checkpoint_data['scheduler_state_dict'])
        
        if self.scaler and 'scaler_state_dict' in checkpoint_data:
            self.scaler.load_state_dict(checkpoint_data['scaler_state_dict'])
        
        # 恢复训练状态
        self.global_step = checkpoint_data.get('global_step', 0)
        self.current_epoch = checkpoint_data.get('current_epoch', 0)
        self.best_metric = checkpoint_data.get('best_metric', None)
        
        self.logger.info(f"检查点加载完成 - Step: {self.global_step}, Epoch: {self.current_epoch}")


# 导出主要类
__all__ = [
    'BaseTrainer'
]