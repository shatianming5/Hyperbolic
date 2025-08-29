"""
统一训练器
适配UnifiedBatch格式，解决训练器接口兼容性问题
提供向后兼容的训练接口，同时支持新的统一数据格式
"""

import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
from typing import Dict, Any, Optional, List, Union, Iterator
import logging
import warnings
from abc import ABC, abstractmethod

from .base_trainer import BaseTrainer
from ..data.unified_batch import UnifiedBatch, DataModality, BatchValidationLevel
from ..data.unified_data_factory import UnifiedDataFactory, DataFlowMode
from ..configs.base_config import H2RoPEExperimentConfig


class UnifiedTrainingMode(object):
    """训练模式"""
    LEGACY_COMPATIBLE = "legacy_compatible"    # 向后兼容模式
    UNIFIED_NATIVE = "unified_native"          # 统一格式原生模式
    ADAPTIVE = "adaptive"                      # 自适应模式


class ModelOutputAdapter:
    """
    模型输出适配器
    解决不同模型输出格式的兼容性问题
    """
    
    @staticmethod
    def adapt_model_output(outputs: Any, 
                          batch: UnifiedBatch,
                          model_type: str = "auto") -> Dict[str, torch.Tensor]:
        """
        适配模型输出为标准格式
        
        Args:
            outputs: 模型输出（可能是tensor、tuple、dict等）
            batch: 输入批数据
            model_type: 模型类型
            
        Returns:
            标准化的输出字典
        """
        adapted_output = {}
        
        # 情况1: 输出是单个张量（通常是logits）
        if torch.is_tensor(outputs):
            adapted_output['logits'] = outputs
            
        # 情况2: 输出是元组
        elif isinstance(outputs, (tuple, list)):
            if len(outputs) >= 1:
                adapted_output['logits'] = outputs[0]
            if len(outputs) >= 2:
                adapted_output['hidden_states'] = outputs[1]
            if len(outputs) >= 3:
                adapted_output['attentions'] = outputs[2]
                
        # 情况3: 输出是字典
        elif isinstance(outputs, dict):
            # 直接使用字典内容
            adapted_output.update(outputs)
            
        # 情况4: 输出是对象（如transformers的输出）
        elif hasattr(outputs, 'logits'):
            adapted_output['logits'] = outputs.logits
            if hasattr(outputs, 'hidden_states'):
                adapted_output['hidden_states'] = outputs.hidden_states
            if hasattr(outputs, 'attentions'):
                adapted_output['attentions'] = outputs.attentions
            if hasattr(outputs, 'loss') and outputs.loss is not None:
                adapted_output['loss'] = outputs.loss
        else:
            warnings.warn(f"未知的模型输出类型: {type(outputs)}")
            adapted_output['raw_output'] = outputs
        
        # 添加元信息
        adapted_output['batch_size'] = batch.batch_size
        adapted_output['modality'] = batch.modality
        
        return adapted_output
    
    @staticmethod
    def compute_unified_loss(adapted_output: Dict[str, torch.Tensor],
                           batch: UnifiedBatch,
                           loss_config: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        """
        统一的损失计算
        
        Args:
            adapted_output: 适配后的模型输出
            batch: 统一批数据
            loss_config: 损失计算配置
            
        Returns:
            计算的损失
        """
        # 如果模型已经计算了损失
        if 'loss' in adapted_output:
            return adapted_output['loss']
        
        # 检查是否有标签
        if batch.labels is None:
            raise ValueError("无法计算损失：批数据中没有标签")
        
        # 检查是否有logits
        if 'logits' not in adapted_output:
            raise ValueError("无法计算损失：模型输出中没有logits")
        
        logits = adapted_output['logits']
        labels = batch.labels
        
        # 根据任务类型计算损失
        if batch.modality == DataModality.TEXT.value:
            # 文本任务：通常是语言建模或分类
            if logits.dim() == 3:  # 语言建模 (batch, seq_len, vocab_size)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    labels.view(-1),
                    ignore_index=-100
                )
            elif logits.dim() == 2:  # 分类 (batch, num_classes)
                loss = F.cross_entropy(logits, labels)
            else:
                raise ValueError(f"不支持的文本logits维度: {logits.dim()}")
                
        elif batch.modality == DataModality.VISION.value:
            # 视觉任务：通常是分类
            if logits.dim() == 2:  # 分类 (batch, num_classes)
                loss = F.cross_entropy(logits, labels)
            else:
                raise ValueError(f"不支持的视觉logits维度: {logits.dim()}")
                
        elif batch.modality == DataModality.MULTIMODAL.value:
            # 多模态任务：需要根据具体任务决定
            # 默认使用交叉熵损失
            if logits.dim() >= 2:
                if labels.dim() == 1:  # 分类标签
                    loss = F.cross_entropy(
                        logits.view(-1, logits.size(-1)),
                        labels
                    )
                else:  # 序列标签
                    loss = F.cross_entropy(
                        logits.view(-1, logits.size(-1)),
                        labels.view(-1),
                        ignore_index=-100
                    )
            else:
                raise ValueError(f"不支持的多模态logits维度: {logits.dim()}")
        else:
            raise ValueError(f"不支持的模态: {batch.modality}")
        
        return loss


class UniversalTrainer(BaseTrainer):
    """
    通用训练器 - 支持UnifiedBatch格式
    
    设计目标：
    1. 完全支持UnifiedBatch格式
    2. 保持向后兼容BaseTrainer接口
    3. 自动适配不同模型输出格式
    4. 优化的性能和错误处理
    """
    
    def __init__(self,
                 config: H2RoPEExperimentConfig,
                 model: torch.nn.Module,
                 data_factory: Union[UnifiedDataFactory, Any],  # 支持新旧工厂
                 device: Optional[torch.device] = None,
                 training_mode: str = UnifiedTrainingMode.ADAPTIVE):
        
        # 根据data_factory类型确定训练模式
        if training_mode == UnifiedTrainingMode.ADAPTIVE:
            if isinstance(data_factory, UnifiedDataFactory):
                self.training_mode = UnifiedTrainingMode.UNIFIED_NATIVE
            else:
                self.training_mode = UnifiedTrainingMode.LEGACY_COMPATIBLE
        else:
            self.training_mode = training_mode
        
        # 如果是legacy factory，尝试包装为unified factory
        if not isinstance(data_factory, UnifiedDataFactory) and self.training_mode == UnifiedTrainingMode.UNIFIED_NATIVE:
            try:
                from ..data.unified_data_factory import migrate_from_legacy_factory
                data_factory = migrate_from_legacy_factory(data_factory)
                self.logger.info("成功将legacy DataFactory迁移到UnifiedDataFactory")
            except Exception as e:
                warnings.warn(f"无法迁移到UnifiedDataFactory: {e}")
                self.training_mode = UnifiedTrainingMode.LEGACY_COMPATIBLE
        
        # 调用父类初始化
        super().__init__(config, model, data_factory, device)
        
        # 初始化模型输出适配器
        self.output_adapter = ModelOutputAdapter()
        
        # 统计信息
        self.unified_stats = {
            'unified_batches_processed': 0,
            'legacy_batches_processed': 0,
            'adaptation_failures': 0,
            'total_training_steps': 0
        }
        
        self.logger.info(f"UniversalTrainer初始化完成，训练模式: {self.training_mode}")
    
    def train_step(self, batch: Union[Dict[str, Any], UnifiedBatch]) -> Dict[str, float]:
        """
        统一的训练步骤
        
        Args:
            batch: 批数据（支持UnifiedBatch或legacy格式）
            
        Returns:
            训练指标字典
        """
        # 将输入转换为UnifiedBatch格式
        if isinstance(batch, UnifiedBatch):
            unified_batch = batch
            self.unified_stats['unified_batches_processed'] += 1
        else:
            # 转换legacy格式
            try:
                unified_batch = self._convert_legacy_batch(batch)
                self.unified_stats['legacy_batches_processed'] += 1
            except Exception as e:
                self.logger.error(f"批数据转换失败: {e}")
                self.unified_stats['adaptation_failures'] += 1
                raise RuntimeError(f"无法转换批数据: {e}") from e
        
        # 验证批数据
        validation_issues = unified_batch.validate_for_training()
        if validation_issues:
            for issue in validation_issues[:3]:  # 只显示前3个问题
                self.logger.warning(f"批数据问题: {issue}")
        
        # 将数据移动到正确设备
        unified_batch = unified_batch.to_device(self.device, non_blocking=True)
        
        # 前向传播
        with autocast(enabled=self.config.training.use_mixed_precision):
            model_inputs = unified_batch.get_model_inputs()
            outputs = self.model(**model_inputs)
            
            # 适配模型输出
            adapted_output = self.output_adapter.adapt_model_output(
                outputs, unified_batch
            )
            
            # 计算损失
            loss = self.compute_loss(adapted_output, unified_batch)
            
            # 梯度累积
            if self.config.training.gradient_accumulation_steps > 1:
                loss = loss / self.config.training.gradient_accumulation_steps
        
        # 反向传播
        self._backward_step(loss)
        
        # 计算训练指标
        step_metrics = self._compute_step_metrics(loss, adapted_output, unified_batch)
        
        # 更新统计
        self.unified_stats['total_training_steps'] += 1
        
        return step_metrics
    
    def compute_loss(self, 
                    adapted_output: Dict[str, torch.Tensor], 
                    batch: UnifiedBatch) -> torch.Tensor:
        """
        统一的损失计算接口
        
        Args:
            adapted_output: 适配后的模型输出
            batch: 统一批数据
            
        Returns:
            损失张量
        """
        try:
            return self.output_adapter.compute_unified_loss(adapted_output, batch)
        except Exception as e:
            self.logger.error(f"损失计算失败: {e}")
            raise RuntimeError(f"无法计算损失: {e}") from e
    
    def evaluate(self) -> Dict[str, float]:
        """
        评估方法 - 支持UnifiedBatch
        """
        self.model.eval()
        eval_metrics = {}
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            if hasattr(self, 'eval_dataloader'):
                eval_iterator = self._get_eval_iterator()
                
                for batch in eval_iterator:
                    # 确保是UnifiedBatch格式
                    if not isinstance(batch, UnifiedBatch):
                        batch = self._convert_legacy_batch(batch)
                    
                    batch = batch.to_device(self.device, non_blocking=True)
                    
                    # 前向传播
                    model_inputs = batch.get_model_inputs()
                    outputs = self.model(**model_inputs)
                    
                    # 适配输出并计算损失
                    adapted_output = self.output_adapter.adapt_model_output(outputs, batch)
                    loss = self.compute_loss(adapted_output, batch)
                    
                    total_loss += loss.item()
                    num_batches += 1
                    
                    # 计算其他指标
                    batch_metrics = self._compute_eval_metrics(adapted_output, batch)
                    for key, value in batch_metrics.items():
                        if key in eval_metrics:
                            eval_metrics[key] += value
                        else:
                            eval_metrics[key] = value
        
        # 平均化指标
        if num_batches > 0:
            eval_metrics['eval_loss'] = total_loss / num_batches
            for key in eval_metrics:
                if key != 'eval_loss':
                    eval_metrics[key] = eval_metrics[key] / num_batches
        
        self.model.train()
        return eval_metrics
    
    def _setup_data_loading(self):
        """
        设置数据加载 - 支持UnifiedDataFactory
        """
        if self.training_mode == UnifiedTrainingMode.UNIFIED_NATIVE:
            self._setup_unified_data_loading()
        else:
            # 调用父类的设置方法
            super()._setup_data_loading()
    
    def _setup_unified_data_loading(self):
        """设置统一数据加载"""
        dataset_configs = self._create_dataset_configs()
        
        # 创建训练数据流
        train_iterator = self.data_factory.create_for_experiment(
            experiment_type=self.config.experiment.experiment_type,
            dataset_configs=dataset_configs,
            split='train',
            flow_mode=DataFlowMode.UNIFIED_SINGLE
        )
        
        # 如果返回的是迭代器，直接使用
        if hasattr(train_iterator, '__iter__'):
            self.train_iterator = train_iterator
        else:
            # 如果是字典，取第一个
            if isinstance(train_iterator, dict):
                self.train_iterator = next(iter(train_iterator.values()))
            else:
                raise ValueError(f"不支持的训练数据流类型: {type(train_iterator)}")
        
        # 创建评估数据流
        try:
            eval_iterator = self.data_factory.create_for_experiment(
                experiment_type=self.config.experiment.experiment_type,
                dataset_configs=dataset_configs,
                split='validation',
                flow_mode=DataFlowMode.UNIFIED_SINGLE
            )
            
            if hasattr(eval_iterator, '__iter__'):
                self.eval_iterator = eval_iterator
            elif isinstance(eval_iterator, dict):
                self.eval_iterator = next(iter(eval_iterator.values()))
            else:
                self.eval_iterator = None
        except Exception as e:
            self.logger.warning(f"无法创建评估数据流: {e}")
            self.eval_iterator = None
    
    def _get_training_iterator(self) -> Iterator[UnifiedBatch]:
        """获取训练迭代器"""
        if hasattr(self, 'train_iterator'):
            return self.train_iterator
        elif hasattr(self, 'train_dataloader'):
            # Legacy模式：包装DataLoader
            return self._wrap_legacy_dataloader(self.train_dataloader)
        else:
            raise ValueError("没有找到训练数据源")
    
    def _get_eval_iterator(self) -> Iterator[UnifiedBatch]:
        """获取评估迭代器"""
        if hasattr(self, 'eval_iterator'):
            return self.eval_iterator
        elif hasattr(self, 'eval_dataloader'):
            # Legacy模式：包装DataLoader
            return self._wrap_legacy_dataloader(self.eval_dataloader)
        else:
            raise ValueError("没有找到评估数据源")
    
    def _wrap_legacy_dataloader(self, dataloader) -> Iterator[UnifiedBatch]:
        """包装legacy DataLoader为UnifiedBatch迭代器"""
        def wrapped_iterator():
            for batch in dataloader:
                yield self._convert_legacy_batch(batch)
        return wrapped_iterator()
    
    def _convert_legacy_batch(self, legacy_batch: Dict[str, Any]) -> UnifiedBatch:
        """转换legacy批数据为UnifiedBatch格式"""
        # 推断模态
        modality = self._infer_batch_modality(legacy_batch)
        
        # 推断数据集名称
        dataset_name = getattr(self, 'current_dataset_name', 'legacy_data')
        
        return UnifiedBatch.from_legacy_batch(
            legacy_batch, 
            modality, 
            dataset_name,
            BatchValidationLevel.BASIC
        )
    
    def _infer_batch_modality(self, batch: Dict[str, Any]) -> str:
        """从批数据推断模态"""
        if 'pixel_values' in batch and 'input_ids' in batch:
            return DataModality.MULTIMODAL.value
        elif 'pixel_values' in batch:
            return DataModality.VISION.value
        elif 'input_ids' in batch or 'text' in batch:
            return DataModality.TEXT.value
        else:
            # 默认为文本模态
            return DataModality.TEXT.value
    
    def _backward_step(self, loss: torch.Tensor):
        """反向传播步骤"""
        # 反向传播
        if self.scaler:
            self.scaler.scale(loss).backward()
            
            # 梯度累积完成后更新参数
            if (self.global_step + 1) % self.config.training.gradient_accumulation_steps == 0:
                # 梯度裁剪
                if self.config.training.gradient_clipping > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.config.training.gradient_clipping
                    )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
                
                if self.scheduler:
                    self.scheduler.step()
                
                self.optimizer.zero_grad()
        else:
            loss.backward()
            
            if (self.global_step + 1) % self.config.training.gradient_accumulation_steps == 0:
                if self.config.training.gradient_clipping > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.training.gradient_clipping
                    )
                
                self.optimizer.step()
                if self.scheduler:
                    self.scheduler.step()
                self.optimizer.zero_grad()
    
    def _compute_step_metrics(self, 
                            loss: torch.Tensor,
                            adapted_output: Dict[str, torch.Tensor],
                            batch: UnifiedBatch) -> Dict[str, float]:
        """计算训练步骤指标"""
        metrics = {
            'loss': loss.item() * self.config.training.gradient_accumulation_steps,
            'learning_rate': self._get_current_lr(),
            'batch_size': batch.batch_size,
            'modality': batch.modality,
            'sequence_length': batch.sequence_length or 0
        }
        
        # 添加模态特定指标
        if batch.modality == DataModality.TEXT.value:
            # 困惑度
            with torch.no_grad():
                perplexity = torch.exp(loss * self.config.training.gradient_accumulation_steps).item()
                perplexity = min(perplexity, 10000)  # 限制最大值
                metrics['perplexity'] = perplexity
        
        elif batch.modality == DataModality.VISION.value:
            # 准确率（如果有标签）
            if 'logits' in adapted_output and batch.labels is not None:
                with torch.no_grad():
                    pred = adapted_output['logits'].argmax(dim=-1)
                    acc = (pred == batch.labels).float().mean().item()
                    metrics['accuracy'] = acc
        
        # 添加性能指标
        memory_usage = batch.get_memory_usage()
        metrics['memory_mb'] = memory_usage['total_mb']
        
        performance_report = batch.get_performance_report()
        metrics['efficiency_score'] = performance_report['efficiency_score']
        
        return metrics
    
    def _compute_eval_metrics(self,
                            adapted_output: Dict[str, torch.Tensor],
                            batch: UnifiedBatch) -> Dict[str, float]:
        """计算评估指标"""
        metrics = {}
        
        if 'logits' in adapted_output and batch.labels is not None:
            logits = adapted_output['logits']
            labels = batch.labels
            
            if batch.modality == DataModality.VISION.value:
                # 视觉分类准确率
                pred = logits.argmax(dim=-1)
                acc = (pred == labels).float().mean().item()
                metrics['accuracy'] = acc
                
            elif batch.modality == DataModality.TEXT.value:
                # 文本任务指标
                if logits.dim() == 2:  # 分类任务
                    pred = logits.argmax(dim=-1)
                    acc = (pred == labels).float().mean().item()
                    metrics['accuracy'] = acc
                elif logits.dim() == 3:  # 语言建模
                    # 计算token级别准确率
                    pred = logits.argmax(dim=-1)
                    # 忽略padding和特殊token
                    mask = (labels != -100) & (labels != 0)
                    if mask.sum() > 0:
                        acc = ((pred == labels) & mask).float().sum() / mask.float().sum()
                        metrics['token_accuracy'] = acc.item()
        
        return metrics
    
    def _get_current_lr(self) -> float:
        """获取当前学习率"""
        if self.scheduler and hasattr(self.scheduler, 'get_last_lr'):
            return self.scheduler.get_last_lr()[0]
        elif self.optimizer:
            return self.optimizer.param_groups[0]['lr']
        else:
            return self.config.training.learning_rate
    
    def get_training_stats(self) -> Dict[str, Any]:
        """获取训练统计信息"""
        base_stats = {
            'training_mode': self.training_mode,
            'global_step': self.global_step,
            'current_epoch': getattr(self, 'current_epoch', 0)
        }
        base_stats.update(self.unified_stats)
        
        # 添加数据工厂统计（如果可用）
        if hasattr(self.data_factory, 'get_stats'):
            base_stats['data_factory_stats'] = self.data_factory.get_stats()
        
        return base_stats
    
    def train_epoch(self) -> Dict[str, float]:
        """
        训练一个epoch - 支持UnifiedBatch
        """
        self.model.train()
        epoch_metrics = {}
        total_loss = 0.0
        num_steps = 0
        
        training_iterator = self._get_training_iterator()
        
        for step, batch in enumerate(training_iterator):
            # 执行训练步骤
            step_metrics = self.train_step(batch)
            
            # 累积指标
            for key, value in step_metrics.items():
                if key in epoch_metrics:
                    epoch_metrics[key] += value
                else:
                    epoch_metrics[key] = value
            
            total_loss += step_metrics['loss']
            num_steps += 1
            self.global_step += 1
            
            # 日志记录
            if self.global_step % self.config.experiment.log_interval == 0:
                self._log_step_metrics(step_metrics, step)
            
            # 评估
            if (self.config.evaluation.evaluation_strategy == "steps" and 
                self.global_step % self.config.evaluation.eval_steps == 0):
                eval_metrics = self.evaluate()
                self._log_eval_metrics(eval_metrics)
            
            # 保存检查点
            if self._should_save_checkpoint():
                self._save_checkpoint()
        
        # 平均化epoch指标
        if num_steps > 0:
            for key in epoch_metrics:
                epoch_metrics[key] = epoch_metrics[key] / num_steps
        
        return epoch_metrics
    
    def _log_step_metrics(self, metrics: Dict[str, float], step: int):
        """记录步骤指标"""
        log_items = [f"Step {step}"]
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                if key == 'learning_rate':
                    log_items.append(f"{key}={value:.2e}")
                elif key in ['loss', 'perplexity']:
                    log_items.append(f"{key}={value:.4f}")
                elif key == 'accuracy':
                    log_items.append(f"{key}={value:.3f}")
                else:
                    log_items.append(f"{key}={value}")
        
        self.logger.info(" | ".join(log_items))
    
    def _log_eval_metrics(self, metrics: Dict[str, float]):
        """记录评估指标"""
        log_items = ["Eval"]
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                log_items.append(f"{key}={value:.4f}")
        
        self.logger.info(" | ".join(log_items))


# === 便捷函数 ===
def create_universal_trainer(config: H2RoPEExperimentConfig,
                           model: torch.nn.Module,
                           data_factory: Any,
                           device: Optional[torch.device] = None) -> UniversalTrainer:
    """便捷函数：创建通用训练器"""
    return UniversalTrainer(config, model, data_factory, device)


def migrate_trainer_to_unified(legacy_trainer: BaseTrainer) -> UniversalTrainer:
    """便捷函数：将legacy训练器迁移到UniversalTrainer"""
    return UniversalTrainer(
        legacy_trainer.config,
        legacy_trainer.model,
        legacy_trainer.data_factory,
        legacy_trainer.device,
        training_mode=UnifiedTrainingMode.LEGACY_COMPATIBLE
    )