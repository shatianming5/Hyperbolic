"""
文本训练器

专门用于H2-RoPE文本任务的训练器：
- 语言建模（WikiText, The Pile）
- 长上下文任务（LongBench）
- 文本生成和问答
- 深度集成data模块的文本数据集
"""

import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
from typing import Dict, Any, Optional, List
import numpy as np

from .base_trainer import BaseTrainer
from ..configs.base_config import H2RoPEExperimentConfig
from ..data import DataFactory


class TextTrainer(BaseTrainer):
    """文本训练器 - 继承自BaseTrainer"""
    
    def __init__(self,
                 config: H2RoPEExperimentConfig,
                 model: torch.nn.Module,
                 data_factory: DataFactory,
                 device: Optional[torch.device] = None):
        
        super().__init__(config, model, data_factory, device)
        
        # 文本特定设置
        self.ignore_index = -100  # 忽略的token索引
        self.task_type = self._determine_task_type()
        
        # 长上下文分析相关
        self.distance_analysis_enabled = (
            self.config.experiment.experiment_type in ['long_context', 'ablation'] 
            and hasattr(self.config.evaluation, 'eval_distance_intervals')
        )
        
        # 生成任务设置
        self.is_generation_task = self.task_type in ['text_generation', 'question_answering', 'summarization']
        
        self.logger.info(f"文本训练器初始化完成 - 任务类型: {self.task_type}")
    
    def _determine_task_type(self) -> str:
        """根据数据集名称确定任务类型"""
        dataset_name = self.config.data.dataset_name.lower()
        
        if 'wikitext' in dataset_name or 'pile' in dataset_name:
            return 'language_modeling'
        elif 'longbench' in dataset_name or 'narrativeqa' in dataset_name:
            return 'question_answering'
        elif 'booksum' in dataset_name:
            return 'summarization'
        else:
            # 默认为语言建模
            return 'language_modeling'
    
    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """单个训练步骤"""
        # 准备数据
        batch = self._prepare_batch(batch)
        
        # 前向传播
        with autocast(enabled=self.config.training.use_mixed_precision):
            outputs = self.model(**batch['inputs'])
            loss = self.compute_loss(outputs, batch)
            
            # 梯度累积
            if self.config.training.gradient_accumulation_steps > 1:
                loss = loss / self.config.training.gradient_accumulation_steps
        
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
        
        # 计算指标
        step_metrics = {
            'loss': loss.item() * self.config.training.gradient_accumulation_steps,
            'learning_rate': self.scheduler.get_last_lr()[0] if self.scheduler else self.config.training.learning_rate
        }
        
        # 添加任务特定指标
        if self.task_type == 'language_modeling':
            with torch.no_grad():
                perplexity = torch.exp(loss * self.config.training.gradient_accumulation_steps).item()
                step_metrics['perplexity'] = min(perplexity, 1000.0)  # 限制极大值
        
        # 计算准确率（如果适用）
        if hasattr(outputs, 'logits') and 'labels' in batch:
            with torch.no_grad():
                predictions = outputs.logits.argmax(dim=-1)
                labels = batch['labels']
                mask = labels != self.ignore_index
                if mask.sum() > 0:
                    accuracy = (predictions == labels)[mask].float().mean().item()
                    step_metrics['accuracy'] = accuracy
        
        return step_metrics
    
    def evaluate(self) -> Dict[str, float]:
        """评估模型"""
        if not self.eval_dataloader:
            return {}
        
        self.model.eval()
        eval_metrics = {
            'eval_loss': 0.0,
            'eval_steps': 0
        }
        
        # 长上下文分析数据
        distance_results = [] if self.distance_analysis_enabled else None
        
        all_predictions = []
        all_references = []
        
        with torch.no_grad():
            for batch in self.eval_dataloader:
                batch = self._prepare_batch(batch)
                
                with autocast(enabled=self.config.training.use_mixed_precision):
                    outputs = self.model(**batch['inputs'])
                    loss = self.compute_loss(outputs, batch)
                
                eval_metrics['eval_loss'] += loss.item()
                eval_metrics['eval_steps'] += 1
                
                # 收集预测和参考答案（用于生成任务）
                if self.is_generation_task:
                    predictions, references = self._extract_predictions_and_references(
                        outputs, batch
                    )
                    all_predictions.extend(predictions)
                    all_references.extend(references)
                
                # 长上下文距离分析
                if self.distance_analysis_enabled:
                    distance_data = self._analyze_attention_distance(outputs, batch)
                    if distance_data:
                        distance_results.extend(distance_data)
        
        # 计算平均指标
        if eval_metrics['eval_steps'] > 0:
            eval_metrics['eval_loss'] /= eval_metrics['eval_steps']
            
            # 计算困惑度
            if self.task_type == 'language_modeling':
                eval_metrics['eval_perplexity'] = min(
                    torch.exp(torch.tensor(eval_metrics['eval_loss'])).item(), 
                    1000.0
                )
        
        # 计算文本生成指标
        if self.is_generation_task and all_predictions and all_references:
            text_metrics = self.metric_aggregator.compute_all_metrics(
                task_type='text_generation',
                predictions=all_predictions,
                references=all_references
            )
            eval_metrics.update({f"eval_{k}": v for k, v in text_metrics.items()})
        
        # 长上下文分析
        if distance_results:
            distance_analysis = self.metric_aggregator.long_context_metrics.compute_distance_performance_curve(
                distance_results,
                distance_key='distance',
                performance_key='accuracy'
            )
            eval_metrics['eval_distance_correlation'] = distance_analysis['correlation']
            eval_metrics['eval_performance_drop'] = distance_analysis['performance_drop']
            
            # 记录距离-性能曲线到日志
            self.experiment_logger.log_distance_performance_curve(
                distance_analysis, self.global_step
            )
        
        self.model.train()
        return eval_metrics
    
    def compute_loss(self, outputs: Any, batch: Dict[str, Any]) -> torch.Tensor:
        """计算损失"""
        if self.task_type == 'language_modeling':
            return self._compute_language_modeling_loss(outputs, batch)
        elif self.is_generation_task:
            return self._compute_generation_loss(outputs, batch)
        else:
            # 默认交叉熵损失
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs
            labels = batch['labels']
            
            # 重塑为计算损失的格式
            logits = logits.view(-1, logits.size(-1))
            labels = labels.view(-1)
            
            loss = F.cross_entropy(logits, labels, ignore_index=self.ignore_index)
            return loss
    
    def _compute_language_modeling_loss(self, outputs: Any, batch: Dict[str, Any]) -> torch.Tensor:
        """计算语言建模损失"""
        logits = outputs.logits if hasattr(outputs, 'logits') else outputs
        
        # 获取标签
        if 'labels' in batch:
            labels = batch['labels']
        else:
            # 对于语言建模，标签是输入序列右移一位
            input_ids = batch['inputs']['input_ids']
            labels = input_ids[..., 1:].contiguous()
            logits = logits[..., :-1, :].contiguous()
        
        # 重塑tensor
        logits = logits.view(-1, logits.size(-1))
        labels = labels.view(-1)
        
        # 计算交叉熵损失
        loss = F.cross_entropy(logits, labels, ignore_index=self.ignore_index)
        
        return loss
    
    def _compute_generation_loss(self, outputs: Any, batch: Dict[str, Any]) -> torch.Tensor:
        """计算生成任务损失"""
        logits = outputs.logits if hasattr(outputs, 'logits') else outputs
        labels = batch['labels']
        
        # 只计算目标部分的损失（跳过输入部分）
        if 'target_mask' in batch:
            target_mask = batch['target_mask']
            # 使用mask只计算目标token的损失
            logits_masked = logits[target_mask]
            labels_masked = labels[target_mask]
            
            if logits_masked.size(0) > 0:
                loss = F.cross_entropy(logits_masked, labels_masked, ignore_index=self.ignore_index)
            else:
                loss = torch.tensor(0.0, device=logits.device, requires_grad=True)
        else:
            # 标准交叉熵损失
            logits = logits.view(-1, logits.size(-1))
            labels = labels.view(-1)
            loss = F.cross_entropy(logits, labels, ignore_index=self.ignore_index)
        
        return loss
    
    def _prepare_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """准备batch数据"""
        prepared_batch = {}
        
        # 处理不同的数据格式
        if isinstance(batch, dict):
            # 检查是否是我们data模块的格式
            if 'text' in batch:
                # 文本数据需要tokenization
                prepared_batch = self._prepare_text_batch(batch)
            elif 'input_ids' in batch:
                # 已经tokenized的数据
                prepared_batch['inputs'] = {k: v.to(self.device) for k, v in batch.items() 
                                          if k != 'labels'}
                if 'labels' in batch:
                    prepared_batch['labels'] = batch['labels'].to(self.device)
            else:
                # 其他格式，直接移动到设备
                prepared_batch = {k: v.to(self.device) if torch.is_tensor(v) else v 
                                for k, v in batch.items()}
        
        return prepared_batch
    
    def _prepare_text_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """准备文本batch"""
        prepared_batch = {'inputs': {}}
        
        # 使用data_factory的文本预处理器
        if hasattr(self.data_factory, 'text_processor') and self.data_factory.text_processor:
            processor = self.data_factory.text_processor
            
            if 'text' in batch:
                texts = batch['text'] if isinstance(batch['text'], list) else [batch['text']]
                
                # Tokenize文本
                encoded = processor.tokenize(texts, return_tensors='pt')
                
                # 移动到设备
                for k, v in encoded.items():
                    prepared_batch['inputs'][k] = v.to(self.device)
                
                # 处理标签
                if self.task_type == 'language_modeling':
                    # 语言建模：标签是输入右移一位
                    input_ids = prepared_batch['inputs']['input_ids']
                    prepared_batch['labels'] = input_ids.clone()
                elif 'target' in batch:
                    # 生成任务：单独的目标
                    targets = batch['target'] if isinstance(batch['target'], list) else [batch['target']]
                    target_encoded = processor.tokenize(targets, return_tensors='pt')
                    prepared_batch['labels'] = target_encoded['input_ids'].to(self.device)
        else:
            # 没有预处理器时的回退处理
            self.logger.warning("没有找到文本预处理器，使用原始数据")
            prepared_batch = batch
        
        return prepared_batch
    
    def _extract_predictions_and_references(self, outputs: Any, batch: Dict[str, Any]) -> tuple:
        """提取预测结果和参考答案"""
        predictions = []
        references = []
        
        try:
            # 获取预测的token IDs
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs
            predicted_ids = logits.argmax(dim=-1)
            
            # 如果有tokenizer，解码预测结果
            if (hasattr(self.data_factory, 'text_processor') and 
                self.data_factory.text_processor and 
                self.data_factory.text_processor.tokenizer):
                
                tokenizer = self.data_factory.text_processor.tokenizer
                
                # 解码预测
                for pred_seq in predicted_ids:
                    pred_text = tokenizer.decode(pred_seq, skip_special_tokens=True)
                    predictions.append(pred_text.strip())
                
                # 解码参考答案
                if 'target' in batch:
                    targets = batch['target'] if isinstance(batch['target'], list) else [batch['target']]
                    references.extend(targets)
                elif 'labels' in batch:
                    for label_seq in batch['labels']:
                        ref_text = tokenizer.decode(label_seq, skip_special_tokens=True)
                        references.append(ref_text.strip())
            else:
                # 没有tokenizer时使用原始文本
                if 'target' in batch:
                    targets = batch['target'] if isinstance(batch['target'], list) else [batch['target']]
                    references.extend(targets)
                    predictions.extend(['generated_text'] * len(targets))  # 占位符
        
        except Exception as e:
            self.logger.warning(f"提取预测结果失败: {e}")
        
        return predictions, references
    
    def _analyze_attention_distance(self, outputs: Any, batch: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
        """分析注意力距离响应"""
        if not hasattr(outputs, 'attentions') or outputs.attentions is None:
            return None
        
        try:
            attention_weights = outputs.attentions[-1]  # 使用最后一层的注意力
            batch_size, num_heads, seq_len, _ = attention_weights.shape
            
            results = []
            
            # 创建位置序列
            positions = torch.arange(seq_len, device=attention_weights.device).unsqueeze(0).expand(batch_size, -1)
            
            # 计算注意力距离响应
            distance_analysis = self.metric_aggregator.long_context_metrics.compute_attention_distance_response(
                attention_weights, positions
            )
            
            # 为每个样本创建结果条目
            for i in range(batch_size):
                # 计算该样本的平均性能（这里用注意力权重的熵作为代理指标）
                sample_attention = attention_weights[i].mean(dim=0)  # 平均所有头
                attention_entropy = -(sample_attention * torch.log(sample_attention + 1e-8)).sum(dim=-1).mean().item()
                
                results.append({
                    'distance': seq_len,  # 使用序列长度作为距离指标
                    'accuracy': attention_entropy,  # 使用注意力熵作为性能指标
                    'sample_id': i
                })
            
            # 记录注意力权重可视化（仅第一个样本）
            if self.global_step % 1000 == 0:  # 每1000步记录一次
                self.experiment_logger.log_attention_weights(
                    attention_weights, self.global_step, "text_attention"
                )
            
            return results
            
        except Exception as e:
            self.logger.warning(f"注意力距离分析失败: {e}")
            return None
    
    def _create_dataset_configs(self) -> List[Dict[str, Any]]:
        """创建文本特定的数据集配置"""
        base_config = super()._create_dataset_configs()[0]
        
        # 添加文本特定配置
        text_config = {
            **base_config,
            'tokenizer': getattr(self.data_factory, 'tokenizer', None),
            'return_attention_mask': True,
            'return_special_tokens_mask': False,
            'task_type': self.task_type
        }
        
        # 长上下文任务的特殊设置
        if self.config.experiment.experiment_type == 'long_context':
            text_config.update({
                'max_length': self.config.data.max_text_length,
                'return_overflowing_tokens': False,
                'stride': 0
            })
        
        return [text_config]


# 导出类
__all__ = [
    'TextTrainer'
]