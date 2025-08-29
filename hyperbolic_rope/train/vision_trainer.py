"""
视觉训练器

专门用于H2-RoPE视觉任务的训练器：
- 图像分类（ImageNet）
- 目标检测（COCO）
- 语义分割（ADE20K）
- 多尺度和分辨率外推评估
- 深度集成data模块的视觉数据集
"""

import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
from PIL import Image

from .base_trainer import BaseTrainer
from ..configs.base_config import H2RoPEExperimentConfig
from ..data import DataFactory


class VisionTrainer(BaseTrainer):
    """视觉训练器 - 继承自BaseTrainer"""
    
    def __init__(self,
                 config: H2RoPEExperimentConfig,
                 model: torch.nn.Module,
                 data_factory: DataFactory,
                 device: Optional[torch.device] = None):
        
        super().__init__(config, model, data_factory, device)
        
        # 视觉特定设置
        self.task_type = self._determine_task_type()
        self.num_classes = config.model.num_classes or 1000  # 默认ImageNet类别数
        
        # 多尺度评估设置
        self.multiscale_eval = hasattr(config.evaluation, 'eval_image_sizes')
        self.eval_sizes = getattr(config.evaluation, 'eval_image_sizes', [224, 384, 448])
        
        # 分辨率外推分析
        self.resolution_analysis_enabled = (
            config.experiment.experiment_type in ['resolution_extrapolation', 'ablation']
        )
        
        # 几何扰动测试
        self.geometric_test_enabled = (
            'geometric' in config.data.dataset_name.lower() or
            config.experiment.experiment_type == 'ablation'
        )
        
        self.logger.info(f"视觉训练器初始化完成 - 任务类型: {self.task_type}")
        if self.multiscale_eval:
            self.logger.info(f"多尺度评估已启用: {self.eval_sizes}")
    
    def _determine_task_type(self) -> str:
        """根据数据集名称和模型配置确定任务类型"""
        dataset_name = self.config.data.dataset_name.lower()
        model_type = self.config.model.model_type.lower()
        
        if 'imagenet' in dataset_name or 'classification' in model_type:
            return 'image_classification'
        elif 'coco' in dataset_name and 'detection' in model_type:
            return 'object_detection'
        elif 'ade20k' in dataset_name or 'segmentation' in model_type:
            return 'semantic_segmentation'
        else:
            # 默认为图像分类
            return 'image_classification'
    
    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """单个训练步骤"""
        # 准备数据
        batch = self._prepare_batch(batch)
        
        # 前向传播
        with autocast(enabled=self.config.training.use_mixed_precision):
            outputs = self.model(batch['images'])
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
        if self.task_type == 'image_classification':
            with torch.no_grad():
                if 'labels' in batch:
                    acc_metrics = self.metric_aggregator.vision_metrics.compute_top_k_accuracy(
                        outputs, batch['labels'], k_values=[1, 5]
                    )
                    step_metrics.update(acc_metrics)
        
        return step_metrics
    
    def evaluate(self) -> Dict[str, float]:
        """评估模型"""
        if not self.eval_dataloader:
            return {}
        
        self.model.eval()
        
        # 标准评估
        standard_metrics = self._evaluate_standard()
        
        # 多尺度评估
        multiscale_metrics = {}
        if self.multiscale_eval:
            multiscale_metrics = self._evaluate_multiscale()
        
        # 合并所有评估结果
        eval_metrics = {**standard_metrics, **multiscale_metrics}
        
        self.model.train()
        return eval_metrics
    
    def _evaluate_standard(self) -> Dict[str, float]:
        """标准评估（单一尺度）"""
        eval_metrics = {
            'eval_loss': 0.0,
            'eval_steps': 0
        }
        
        # 收集所有预测和标签
        all_predictions = []
        all_targets = []
        all_losses = []
        
        with torch.no_grad():
            for batch in self.eval_dataloader:
                batch = self._prepare_batch(batch)
                
                with autocast(enabled=self.config.training.use_mixed_precision):
                    outputs = self.model(batch['images'])
                    loss = self.compute_loss(outputs, batch)
                
                all_losses.append(loss.item())
                eval_metrics['eval_steps'] += 1
                
                # 收集预测结果
                if self.task_type == 'image_classification' and 'labels' in batch:
                    all_predictions.append(outputs.cpu())
                    all_targets.append(batch['labels'].cpu())
                elif self.task_type == 'object_detection' and 'targets' in batch:
                    all_predictions.append(outputs.cpu())
                    all_targets.extend(batch['targets'])
                elif self.task_type == 'semantic_segmentation' and 'masks' in batch:
                    all_predictions.append(outputs.cpu())
                    all_targets.append(batch['masks'].cpu())
        
        # 计算平均损失
        if all_losses:
            eval_metrics['eval_loss'] = np.mean(all_losses)
        
        # 计算任务特定指标
        if all_predictions and all_targets:
            task_metrics = self._compute_task_metrics(all_predictions, all_targets)
            eval_metrics.update({f"eval_{k}": v for k, v in task_metrics.items()})
        
        return eval_metrics
    
    def _evaluate_multiscale(self) -> Dict[str, float]:
        """多尺度评估"""
        multiscale_metrics = {}
        
        for size in self.eval_sizes:
            if size == self.config.data.image_size:
                continue  # 跳过标准尺寸（已经在标准评估中完成）
            
            size_metrics = self._evaluate_at_scale(size)
            
            # 添加尺寸前缀
            for key, value in size_metrics.items():
                multiscale_metrics[f"eval_{size}_{key}"] = value
        
        # 计算分辨率外推分析
        if self.resolution_analysis_enabled and len(multiscale_metrics) > 0:
            extrapolation_analysis = self._analyze_resolution_extrapolation(multiscale_metrics)
            multiscale_metrics.update(extrapolation_analysis)
        
        return multiscale_metrics
    
    def _evaluate_at_scale(self, image_size: int) -> Dict[str, float]:
        """在指定尺度下评估"""
        metrics = {
            'loss': 0.0,
            'steps': 0
        }
        
        all_predictions = []
        all_targets = []
        
        # 创建该尺度的图像预处理器
        if hasattr(self.data_factory, 'image_processor'):
            transform = self.data_factory.image_processor.get_transform(
                size=image_size, 
                augment=False, 
                normalize=True
            )
        else:
            # 使用基本的resize和normalize
            from torchvision import transforms
            transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        
        with torch.no_grad():
            for batch in self.eval_dataloader:
                # 重新处理图像到指定尺寸
                if 'image' in batch:
                    # 单张图像
                    images = [batch['image']] if not isinstance(batch['image'], list) else batch['image']
                elif 'images' in batch:
                    # 批量图像
                    images = batch['images']
                else:
                    continue
                
                # 应用新的变换
                processed_images = []
                for img in images:
                    if torch.is_tensor(img):
                        # 如果已经是tensor，先转回PIL
                        img_pil = transforms.ToPILImage()(img.cpu())
                    else:
                        img_pil = img
                    
                    processed_img = transform(img_pil)
                    processed_images.append(processed_img)
                
                # 创建新的batch
                scaled_batch = {
                    'images': torch.stack(processed_images).to(self.device)
                }
                
                # 保留其他信息
                for key in ['labels', 'targets', 'masks']:
                    if key in batch:
                        scaled_batch[key] = batch[key].to(self.device) if torch.is_tensor(batch[key]) else batch[key]
                
                # 前向传播
                with autocast(enabled=self.config.training.use_mixed_precision):
                    outputs = self.model(scaled_batch['images'])
                    loss = self.compute_loss(outputs, scaled_batch)
                
                metrics['loss'] += loss.item()
                metrics['steps'] += 1
                
                # 收集预测结果
                if 'labels' in scaled_batch:
                    all_predictions.append(outputs.cpu())
                    all_targets.append(scaled_batch['labels'].cpu())
        
        # 计算平均指标
        if metrics['steps'] > 0:
            metrics['loss'] /= metrics['steps']
        
        # 计算任务特定指标
        if all_predictions and all_targets:
            task_metrics = self._compute_task_metrics(all_predictions, all_targets)
            metrics.update(task_metrics)
        
        return metrics
    
    def _compute_task_metrics(self, predictions: List[torch.Tensor], targets: List[torch.Tensor]) -> Dict[str, float]:
        """计算任务特定指标"""
        if self.task_type == 'image_classification':
            return self._compute_classification_metrics(predictions, targets)
        elif self.task_type == 'object_detection':
            return self._compute_detection_metrics(predictions, targets)
        elif self.task_type == 'semantic_segmentation':
            return self._compute_segmentation_metrics(predictions, targets)
        else:
            return {}
    
    def _compute_classification_metrics(self, predictions: List[torch.Tensor], targets: List[torch.Tensor]) -> Dict[str, float]:
        """计算图像分类指标"""
        # 合并所有预测和目标
        all_preds = torch.cat(predictions, dim=0)
        all_targets = torch.cat(targets, dim=0)
        
        # 计算Top-K准确率
        metrics = self.metric_aggregator.vision_metrics.compute_top_k_accuracy(
            all_preds, all_targets, k_values=[1, 5]
        )
        
        return metrics
    
    def _compute_detection_metrics(self, predictions: List[torch.Tensor], targets: List) -> Dict[str, float]:
        """计算目标检测指标"""
        # 这里简化处理，实际项目中需要根据具体的检测模型格式调整
        try:
            if len(predictions) > 0 and len(targets) > 0:
                # 假设预测是类别概率
                all_preds = torch.cat(predictions, dim=0)
                
                # 简化的mAP计算（实际需要更复杂的处理）
                if hasattr(targets[0], 'shape') and len(targets[0].shape) > 1:
                    all_targets = torch.cat([t if torch.is_tensor(t) else torch.tensor(t) for t in targets], dim=0)
                    map_score = self.metric_aggregator.vision_metrics.compute_map(
                        all_preds, all_targets, self.num_classes
                    )
                    return {'map': map_score}
        except Exception as e:
            self.logger.warning(f"检测指标计算失败: {e}")
        
        return {'map': 0.0}
    
    def _compute_segmentation_metrics(self, predictions: List[torch.Tensor], targets: List[torch.Tensor]) -> Dict[str, float]:
        """计算语义分割指标"""
        try:
            # 合并所有预测和目标
            all_preds = torch.cat(predictions, dim=0)
            all_targets = torch.cat(targets, dim=0)
            
            # 计算IoU
            iou_metrics = self.metric_aggregator.vision_metrics.compute_iou(
                all_preds, all_targets, self.num_classes
            )
            
            return iou_metrics
        except Exception as e:
            self.logger.warning(f"分割指标计算失败: {e}")
            return {'miou': 0.0}
    
    def _analyze_resolution_extrapolation(self, multiscale_metrics: Dict[str, float]) -> Dict[str, float]:
        """分析分辨率外推性能"""
        analysis = {}
        
        try:
            # 提取不同尺度的主要指标
            base_size = self.config.data.image_size
            base_metric_key = 'top1_accuracy' if self.task_type == 'image_classification' else 'map'
            
            # 收集不同尺度的性能
            scale_performance = {}
            for key, value in multiscale_metrics.items():
                if base_metric_key in key:
                    # 提取尺度信息
                    parts = key.split('_')
                    if len(parts) >= 2 and parts[1].isdigit():
                        scale = int(parts[1])
                        scale_performance[scale] = value
            
            if len(scale_performance) > 1:
                scales = sorted(scale_performance.keys())
                performances = [scale_performance[s] for s in scales]
                
                # 计算性能衰减率
                base_perf = scale_performance.get(base_size, performances[0])
                max_scale = max(scales)
                max_scale_perf = scale_performance[max_scale]
                
                if base_perf > 0:
                    performance_drop = (base_perf - max_scale_perf) / base_perf * 100
                    analysis['resolution_extrapolation_drop'] = performance_drop
                
                # 计算扩展比例
                scale_ratio = max_scale / base_size
                analysis['max_scale_ratio'] = scale_ratio
                
                # 计算平均性能衰减率
                if len(performances) > 1:
                    performance_slope = (performances[-1] - performances[0]) / (scales[-1] - scales[0])
                    analysis['performance_slope'] = performance_slope
        
        except Exception as e:
            self.logger.warning(f"分辨率外推分析失败: {e}")
        
        return analysis
    
    def compute_loss(self, outputs: Any, batch: Dict[str, Any]) -> torch.Tensor:
        """计算损失"""
        if self.task_type == 'image_classification':
            return self._compute_classification_loss(outputs, batch)
        elif self.task_type == 'object_detection':
            return self._compute_detection_loss(outputs, batch)
        elif self.task_type == 'semantic_segmentation':
            return self._compute_segmentation_loss(outputs, batch)
        else:
            # 默认分类损失
            if 'labels' in batch:
                return F.cross_entropy(outputs, batch['labels'])
            else:
                return torch.tensor(0.0, device=outputs.device, requires_grad=True)
    
    def _compute_classification_loss(self, outputs: torch.Tensor, batch: Dict[str, Any]) -> torch.Tensor:
        """计算图像分类损失"""
        if 'labels' in batch:
            return F.cross_entropy(outputs, batch['labels'])
        else:
            return torch.tensor(0.0, device=outputs.device, requires_grad=True)
    
    def _compute_detection_loss(self, outputs: Any, batch: Dict[str, Any]) -> torch.Tensor:
        """计算目标检测损失"""
        # 简化的检测损失计算
        # 实际实现需要根据具体的检测模型调整
        if hasattr(outputs, 'loss') and outputs.loss is not None:
            return outputs.loss
        elif 'targets' in batch:
            # 简化处理：使用分类损失作为替代
            if hasattr(outputs, 'logits'):
                # 假设targets包含类别信息
                try:
                    labels = torch.tensor([t.get('labels', [0])[0] if isinstance(t, dict) else 0 
                                         for t in batch['targets']], device=outputs.logits.device)
                    return F.cross_entropy(outputs.logits, labels)
                except:
                    pass
            
            return torch.tensor(0.0, device=next(iter(outputs.values())).device if isinstance(outputs, dict) 
                              else outputs.device, requires_grad=True)
        else:
            device = next(iter(outputs.values())).device if isinstance(outputs, dict) else outputs.device
            return torch.tensor(0.0, device=device, requires_grad=True)
    
    def _compute_segmentation_loss(self, outputs: torch.Tensor, batch: Dict[str, Any]) -> torch.Tensor:
        """计算语义分割损失"""
        if 'masks' in batch:
            targets = batch['masks']
            
            # 确保输出和目标的形状匹配
            if outputs.dim() == 4 and targets.dim() == 3:
                # outputs: [B, C, H, W], targets: [B, H, W]
                return F.cross_entropy(outputs, targets, ignore_index=255)
            elif outputs.dim() == 3 and targets.dim() == 3:
                # 已经是正确的形状
                return F.cross_entropy(outputs, targets, ignore_index=255)
            else:
                # 尝试重塑
                outputs = outputs.view(-1, outputs.size(-1))
                targets = targets.view(-1)
                return F.cross_entropy(outputs, targets, ignore_index=255)
        else:
            return torch.tensor(0.0, device=outputs.device, requires_grad=True)
    
    def _prepare_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """准备batch数据"""
        prepared_batch = {}
        
        # 处理图像数据
        if 'image' in batch:
            # 单张图像
            images = batch['image']
            if not torch.is_tensor(images):
                # 如果是PIL图像，需要转换
                if hasattr(self.data_factory, 'image_processor'):
                    transform = self.data_factory.image_processor.get_transform(
                        size=self.config.data.image_size, 
                        augment=False, 
                        normalize=True
                    )
                    images = transform(images)
                else:
                    from torchvision import transforms
                    transform = transforms.Compose([
                        transforms.Resize((self.config.data.image_size, self.config.data.image_size)),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                    ])
                    images = transform(images)
            
            prepared_batch['images'] = images.unsqueeze(0).to(self.device)
            
        elif 'images' in batch:
            # 批量图像
            images = batch['images']
            if torch.is_tensor(images):
                prepared_batch['images'] = images.to(self.device)
            else:
                # 处理PIL图像列表
                processed_images = []
                if hasattr(self.data_factory, 'image_processor'):
                    transform = self.data_factory.image_processor.get_transform(
                        size=self.config.data.image_size, 
                        augment=False, 
                        normalize=True
                    )
                else:
                    from torchvision import transforms
                    transform = transforms.Compose([
                        transforms.Resize((self.config.data.image_size, self.config.data.image_size)),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                    ])
                
                for img in images:
                    processed_images.append(transform(img))
                
                prepared_batch['images'] = torch.stack(processed_images).to(self.device)
        
        # 处理标签/目标
        for key in ['labels', 'label', 'targets', 'masks']:
            if key in batch:
                value = batch[key]
                if torch.is_tensor(value):
                    prepared_batch[key] = value.to(self.device)
                else:
                    prepared_batch[key] = value  # 保持原格式（如COCO targets）
        
        return prepared_batch
    
    def _create_dataset_configs(self) -> List[Dict[str, Any]]:
        """创建视觉特定的数据集配置"""
        base_config = super()._create_dataset_configs()[0]
        
        # 添加视觉特定配置
        vision_config = {
            **base_config,
            'image_processor': getattr(self.data_factory, 'image_processor', None),
            'task_type': self.task_type,
            'num_classes': self.num_classes
        }
        
        # 几何扰动测试的特殊设置
        if self.geometric_test_enabled:
            vision_config.update({
                'perturbation_types': ['rotation', 'scale', 'translation'],
                'perturbation_strengths': [0.1, 0.3, 0.5]
            })
        
        return [vision_config]


# 导出类
__all__ = [
    'VisionTrainer'
]