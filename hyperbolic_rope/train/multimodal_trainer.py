"""
多模态训练器

专门用于H2-RoPE多模态任务的训练器：
- 图文检索（Flickr30k, MS-COCO Captions）
- 长文本VQA
- 多图序列理解
- 跨模态注意力分析
- 深度集成data模块的多模态数据集
"""

import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
from typing import Dict, Any, Optional, List, Tuple
import numpy as np

from .base_trainer import BaseTrainer
from ..configs.base_config import H2RoPEExperimentConfig
from ..data import DataFactory


class MultimodalTrainer(BaseTrainer):
    """多模态训练器 - 继承自BaseTrainer"""
    
    def __init__(self,
                 config: H2RoPEExperimentConfig,
                 model: torch.nn.Module,
                 data_factory: DataFactory,
                 device: Optional[torch.device] = None):
        
        super().__init__(config, model, data_factory, device)
        
        # 多模态特定设置
        self.task_type = self._determine_task_type()
        self.max_text_length = config.data.max_text_length
        self.image_size = config.data.image_size
        
        # 检索任务设置
        self.retrieval_k_values = getattr(config.evaluation, 'eval_retrieval_k', [1, 5, 10])
        
        # 长文本多模态分析
        self.long_multimodal_analysis = (
            config.experiment.experiment_type in ['long_context', 'multimodal_alignment', 'ablation']
        )
        
        # 多图序列设置
        self.max_images = getattr(config.evaluation, 'eval_max_images', 8)
        self.supports_multi_image = 'multi_image' in config.data.dataset_name.lower()
        
        # 跨模态注意力分析
        self.cross_modal_attention_analysis = True
        
        self.logger.info(f"多模态训练器初始化完成 - 任务类型: {self.task_type}")
        if self.supports_multi_image:
            self.logger.info(f"多图序列支持已启用，最大图像数: {self.max_images}")
    
    def _determine_task_type(self) -> str:
        """根据数据集名称确定任务类型"""
        dataset_name = self.config.data.dataset_name.lower()
        
        if 'flickr' in dataset_name or 'retrieval' in dataset_name:
            return 'image_text_retrieval'
        elif 'vqa' in dataset_name:
            return 'vqa'
        elif 'multi_image' in dataset_name:
            return 'multi_image_vqa'
        elif 'coco' in dataset_name and 'caption' in dataset_name:
            return 'image_text_retrieval'
        else:
            # 默认为图文检索
            return 'image_text_retrieval'
    
    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """单个训练步骤"""
        # 准备数据
        batch = self._prepare_batch(batch)
        
        # 前向传播
        with autocast(enabled=self.config.training.use_mixed_precision):
            outputs = self._forward_pass(batch)
            loss = self.compute_loss(outputs, batch)
            
            # 梯度累积
            if self.config.training.gradient_accumulation_steps > 1:
                loss = loss / self.config.training.gradient_accumulation_steps
        
        # 反向传播
        if self.scaler:
            self.scaler.scale(loss).backward()
            
            if (self.global_step + 1) % self.config.training.gradient_accumulation_steps == 0:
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
        
        # 计算训练指标
        step_metrics = {
            'loss': loss.item() * self.config.training.gradient_accumulation_steps,
            'learning_rate': self.scheduler.get_last_lr()[0] if self.scheduler else self.config.training.learning_rate
        }
        
        # 计算任务特定指标
        if self.task_type == 'image_text_retrieval':
            with torch.no_grad():
                if hasattr(outputs, 'similarity_matrix'):
                    # 计算检索准确率
                    retrieval_metrics = self.metric_aggregator.multimodal_metrics.compute_retrieval_metrics(
                        outputs.similarity_matrix, k_values=[1]
                    )
                    step_metrics['recall@1'] = retrieval_metrics.get('recall@1', 0.0)
        
        return step_metrics
    
    def _forward_pass(self, batch: Dict[str, Any]) -> Any:
        """执行前向传播"""
        if self.task_type == 'image_text_retrieval':
            return self._forward_retrieval(batch)
        elif self.task_type == 'vqa' or self.task_type == 'multi_image_vqa':
            return self._forward_vqa(batch)
        else:
            # 通用前向传播
            inputs = {}
            if 'images' in batch:
                inputs['images'] = batch['images']
            if 'input_ids' in batch:
                inputs['input_ids'] = batch['input_ids']
            if 'attention_mask' in batch:
                inputs['attention_mask'] = batch['attention_mask']
            
            return self.model(**inputs)
    
    def _forward_retrieval(self, batch: Dict[str, Any]) -> Any:
        """图文检索前向传播"""
        # 提取图像和文本特征
        if hasattr(self.model, 'encode_image') and hasattr(self.model, 'encode_text'):
            # CLIP-like模型
            image_features = self.model.encode_image(batch['images'])
            text_features = self.model.encode_text(batch['input_ids'], batch.get('attention_mask'))
            
            # 计算相似度矩阵
            similarity_matrix = torch.matmul(image_features, text_features.T)
            
            # 创建输出对象
            class RetrievalOutputs:
                def __init__(self, sim_matrix, img_feat, txt_feat):
                    self.similarity_matrix = sim_matrix
                    self.image_features = img_feat
                    self.text_features = txt_feat
                    self.logits = sim_matrix  # 兼容性
            
            return RetrievalOutputs(similarity_matrix, image_features, text_features)
        else:
            # 通用多模态模型
            inputs = {
                'images': batch['images'],
                'input_ids': batch['input_ids']
            }
            if 'attention_mask' in batch:
                inputs['attention_mask'] = batch['attention_mask']
            
            return self.model(**inputs)
    
    def _forward_vqa(self, batch: Dict[str, Any]) -> Any:
        """VQA前向传播"""
        inputs = {
            'input_ids': batch['input_ids'],
        }
        
        if 'images' in batch:
            inputs['images'] = batch['images']
        elif 'image' in batch:
            inputs['images'] = batch['image']
        
        if 'attention_mask' in batch:
            inputs['attention_mask'] = batch['attention_mask']
        
        # 处理多图情况
        if self.supports_multi_image and 'image_mask' in batch:
            inputs['image_mask'] = batch['image_mask']
        
        return self.model(**inputs)
    
    def evaluate(self) -> Dict[str, float]:
        """评估模型"""
        if not self.eval_dataloader:
            return {}
        
        self.model.eval()
        
        if self.task_type == 'image_text_retrieval':
            eval_metrics = self._evaluate_retrieval()
        elif self.task_type == 'vqa' or self.task_type == 'multi_image_vqa':
            eval_metrics = self._evaluate_vqa()
        else:
            eval_metrics = self._evaluate_general()
        
        self.model.train()
        return eval_metrics
    
    def _evaluate_retrieval(self) -> Dict[str, float]:
        """评估图文检索"""
        eval_metrics = {
            'eval_loss': 0.0,
            'eval_steps': 0
        }
        
        # 收集所有相似度矩阵
        all_similarities = []
        all_losses = []
        
        with torch.no_grad():
            for batch in self.eval_dataloader:
                batch = self._prepare_batch(batch)
                
                with autocast(enabled=self.config.training.use_mixed_precision):
                    outputs = self._forward_pass(batch)
                    loss = self.compute_loss(outputs, batch)
                
                all_losses.append(loss.item())
                eval_metrics['eval_steps'] += 1
                
                # 收集相似度矩阵
                if hasattr(outputs, 'similarity_matrix'):
                    all_similarities.append(outputs.similarity_matrix.cpu())
        
        # 计算平均损失
        if all_losses:
            eval_metrics['eval_loss'] = np.mean(all_losses)
        
        # 计算检索指标
        if all_similarities:
            # 合并所有相似度矩阵
            combined_similarities = torch.cat(all_similarities, dim=0)
            
            # 计算检索指标
            retrieval_metrics = self.metric_aggregator.multimodal_metrics.compute_retrieval_metrics(
                combined_similarities, k_values=self.retrieval_k_values
            )
            
            eval_metrics.update({f"eval_{k}": v for k, v in retrieval_metrics.items()})
        
        return eval_metrics
    
    def _evaluate_vqa(self) -> Dict[str, float]:
        """评估VQA"""
        eval_metrics = {
            'eval_loss': 0.0,
            'eval_steps': 0
        }
        
        all_predictions = []
        all_references = []
        all_losses = []
        
        with torch.no_grad():
            for batch in self.eval_dataloader:
                batch = self._prepare_batch(batch)
                
                with autocast(enabled=self.config.training.use_mixed_precision):
                    outputs = self._forward_pass(batch)
                    loss = self.compute_loss(outputs, batch)
                
                all_losses.append(loss.item())
                eval_metrics['eval_steps'] += 1
                
                # 提取预测和参考答案
                predictions, references = self._extract_vqa_predictions(outputs, batch)
                all_predictions.extend(predictions)
                all_references.extend(references)
        
        # 计算平均损失
        if all_losses:
            eval_metrics['eval_loss'] = np.mean(all_losses)
        
        # 计算VQA准确率
        if all_predictions and all_references:
            # 处理多个参考答案的情况
            processed_references = []
            for ref in all_references:
                if isinstance(ref, list):
                    processed_references.append(ref)
                else:
                    processed_references.append([ref])
            
            vqa_accuracy = self.metric_aggregator.multimodal_metrics.compute_vqa_accuracy(
                all_predictions, processed_references
            )
            eval_metrics['eval_vqa_accuracy'] = vqa_accuracy
        
        return eval_metrics
    
    def _evaluate_general(self) -> Dict[str, float]:
        """通用评估"""
        eval_metrics = {
            'eval_loss': 0.0,
            'eval_steps': 0
        }
        
        all_losses = []
        
        with torch.no_grad():
            for batch in self.eval_dataloader:
                batch = self._prepare_batch(batch)
                
                with autocast(enabled=self.config.training.use_mixed_precision):
                    outputs = self._forward_pass(batch)
                    loss = self.compute_loss(outputs, batch)
                
                all_losses.append(loss.item())
                eval_metrics['eval_steps'] += 1
        
        if all_losses:
            eval_metrics['eval_loss'] = np.mean(all_losses)
        
        return eval_metrics
    
    def _extract_vqa_predictions(self, outputs: Any, batch: Dict[str, Any]) -> Tuple[List[str], List[str]]:
        """提取VQA预测结果"""
        predictions = []
        references = []
        
        try:
            # 获取logits并生成预测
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
                
                # 获取参考答案
                if 'answer' in batch:
                    answers = batch['answer'] if isinstance(batch['answer'], list) else [batch['answer']]
                    references.extend(answers)
                elif 'answers' in batch:
                    references.extend(batch['answers'])
            else:
                # 没有tokenizer时的处理
                if 'answer' in batch:
                    answers = batch['answer'] if isinstance(batch['answer'], list) else [batch['answer']]
                    references.extend(answers)
                    predictions.extend(['generated_answer'] * len(answers))
        
        except Exception as e:
            self.logger.warning(f"VQA预测提取失败: {e}")
        
        return predictions, references
    
    def compute_loss(self, outputs: Any, batch: Dict[str, Any]) -> torch.Tensor:
        """计算损失"""
        if self.task_type == 'image_text_retrieval':
            return self._compute_retrieval_loss(outputs, batch)
        elif self.task_type == 'vqa' or self.task_type == 'multi_image_vqa':
            return self._compute_vqa_loss(outputs, batch)
        else:
            return self._compute_general_loss(outputs, batch)
    
    def _compute_retrieval_loss(self, outputs: Any, batch: Dict[str, Any]) -> torch.Tensor:
        """计算检索损失"""
        if hasattr(outputs, 'similarity_matrix'):
            # 对比学习损失
            similarity_matrix = outputs.similarity_matrix
            batch_size = similarity_matrix.size(0)
            
            # 创建正样本标签（对角线为正样本）
            labels = torch.arange(batch_size, device=similarity_matrix.device)
            
            # 计算对称的对比损失
            loss_i2t = F.cross_entropy(similarity_matrix, labels)
            loss_t2i = F.cross_entropy(similarity_matrix.T, labels)
            
            loss = (loss_i2t + loss_t2i) / 2
            return loss
        elif hasattr(outputs, 'loss') and outputs.loss is not None:
            return outputs.loss
        else:
            # 回退到通用损失
            return self._compute_general_loss(outputs, batch)
    
    def _compute_vqa_loss(self, outputs: Any, batch: Dict[str, Any]) -> torch.Tensor:
        """计算VQA损失"""
        if hasattr(outputs, 'loss') and outputs.loss is not None:
            return outputs.loss
        
        logits = outputs.logits if hasattr(outputs, 'logits') else outputs
        
        if 'labels' in batch:
            # 标准交叉熵损失
            labels = batch['labels']
            if logits.dim() > 2:
                logits = logits.view(-1, logits.size(-1))
                labels = labels.view(-1)
            
            loss = F.cross_entropy(logits, labels, ignore_index=-100)
            return loss
        else:
            # 没有标签时返回零损失
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
    
    def _compute_general_loss(self, outputs: Any, batch: Dict[str, Any]) -> torch.Tensor:
        """计算通用损失"""
        if hasattr(outputs, 'loss') and outputs.loss is not None:
            return outputs.loss
        
        logits = outputs.logits if hasattr(outputs, 'logits') else outputs
        
        if 'labels' in batch:
            labels = batch['labels']
            if logits.dim() > 2:
                logits = logits.view(-1, logits.size(-1))
                labels = labels.view(-1)
            
            return F.cross_entropy(logits, labels, ignore_index=-100)
        else:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
    
    def _prepare_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """准备batch数据"""
        prepared_batch = {}
        
        # 处理图像数据
        if 'image' in batch:
            images = batch['image']
            if not torch.is_tensor(images):
                images = self._process_images([images])[0]
            prepared_batch['images'] = images.unsqueeze(0).to(self.device)
            
        elif 'images' in batch:
            images = batch['images']
            if torch.is_tensor(images):
                prepared_batch['images'] = images.to(self.device)
            else:
                prepared_batch['images'] = self._process_images(images).to(self.device)
        
        # 处理文本数据
        if 'caption' in batch:
            # 图文检索任务
            captions = batch['caption'] if isinstance(batch['caption'], list) else [batch['caption']]
            text_data = self._process_texts(captions)
            prepared_batch.update(text_data)
            
        elif 'full_text' in batch:
            # VQA任务
            texts = batch['full_text'] if isinstance(batch['full_text'], list) else [batch['full_text']]
            text_data = self._process_texts(texts)
            prepared_batch.update(text_data)
            
        elif 'text_tokens' in batch:
            # 已经tokenized的文本
            text_tokens = batch['text_tokens']
            if hasattr(text_tokens, 'input_ids'):
                prepared_batch['input_ids'] = text_tokens.input_ids.to(self.device)
                if hasattr(text_tokens, 'attention_mask'):
                    prepared_batch['attention_mask'] = text_tokens.attention_mask.to(self.device)
        
        # 处理其他字段
        for key in ['answer', 'answers', 'labels', 'image_mask', 'target']:
            if key in batch:
                value = batch[key]
                if torch.is_tensor(value):
                    prepared_batch[key] = value.to(self.device)
                else:
                    prepared_batch[key] = value
        
        return prepared_batch
    
    def _process_images(self, images: List) -> torch.Tensor:
        """处理图像列表"""
        processed_images = []
        
        # 获取图像处理器
        if hasattr(self.data_factory, 'image_processor'):
            transform = self.data_factory.image_processor.get_transform(
                size=self.image_size, 
                augment=False, 
                normalize=True
            )
        else:
            from torchvision import transforms
            transform = transforms.Compose([
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        
        for img in images:
            if torch.is_tensor(img):
                processed_images.append(img)
            else:
                processed_img = transform(img)
                processed_images.append(processed_img)
        
        return torch.stack(processed_images)
    
    def _process_texts(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        """处理文本列表"""
        if (hasattr(self.data_factory, 'text_processor') and 
            self.data_factory.text_processor and 
            self.data_factory.text_processor.tokenizer):
            
            encoded = self.data_factory.text_processor.tokenize(
                texts, 
                return_tensors='pt'
            )
            
            return {k: v.to(self.device) for k, v in encoded.items()}
        else:
            # 没有预处理器时的简单处理
            self.logger.warning("没有找到文本预处理器")
            return {
                'input_ids': torch.zeros((len(texts), self.max_text_length), 
                                       dtype=torch.long, device=self.device),
                'attention_mask': torch.ones((len(texts), self.max_text_length), 
                                           dtype=torch.long, device=self.device)
            }
    
    def _create_dataset_configs(self) -> List[Dict[str, Any]]:
        """创建多模态特定的数据集配置"""
        base_config = super()._create_dataset_configs()[0]
        
        # 添加多模态特定配置
        multimodal_config = {
            **base_config,
            'text_processor': getattr(self.data_factory, 'text_processor', None),
            'image_processor': getattr(self.data_factory, 'image_processor', None),
            'task_type': self.task_type,
            'max_images': self.max_images if self.supports_multi_image else 1,
            'cross_modal_attention': self.cross_modal_attention_analysis
        }
        
        # 长文本多模态的特殊设置
        if self.long_multimodal_analysis:
            multimodal_config.update({
                'max_text_length': self.max_text_length,
                'enable_long_context_analysis': True
            })
        
        return [multimodal_config]


# 导出类
__all__ = [
    'MultimodalTrainer'
]