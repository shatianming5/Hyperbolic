"""
评测指标模块

为H2-RoPE研究提供全面的评测指标：
- 文本任务：PPL, BLEU, Rouge等
- 视觉任务：Top-k准确率, mAP, mIoU等  
- 多模态任务：检索指标, VQA准确率等
- 长程依赖评估：距离-性能分析
"""

import torch
import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Union
import logging
from collections import defaultdict
import math

try:
    from rouge_score import rouge_scorer
    HAS_ROUGE = True
except ImportError:
    HAS_ROUGE = False

try:
    import nltk
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    HAS_NLTK = True
except ImportError:
    HAS_NLTK = False

try:
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, average_precision_score
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


class TextMetrics:
    """文本任务评测指标"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # 初始化ROUGE scorer
        if HAS_ROUGE:
            self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        
        # 初始化BLEU smoothing
        if HAS_NLTK:
            self.bleu_smoothing = SmoothingFunction().method1
    
    def compute_perplexity(self, logits: torch.Tensor, targets: torch.Tensor, 
                          ignore_index: int = -100) -> float:
        """计算困惑度 (Perplexity)"""
        # 计算交叉熵损失
        loss_fn = torch.nn.CrossEntropyLoss(ignore_index=ignore_index, reduction='mean')
        loss = loss_fn(logits.view(-1, logits.size(-1)), targets.view(-1))
        
        # 计算困惑度
        perplexity = torch.exp(loss).item()
        return perplexity
    
    def compute_bleu(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """计算BLEU分数"""
        if not HAS_NLTK:
            self.logger.warning("NLTK not available, returning zero BLEU scores")
            return {'bleu1': 0.0, 'bleu2': 0.0, 'bleu3': 0.0, 'bleu4': 0.0}
        
        bleu_scores = {'bleu1': [], 'bleu2': [], 'bleu3': [], 'bleu4': []}
        
        for pred, ref in zip(predictions, references):
            pred_tokens = pred.split()
            ref_tokens = [ref.split()]
            
            # 计算不同n-gram的BLEU
            bleu1 = sentence_bleu(ref_tokens, pred_tokens, weights=(1, 0, 0, 0), smoothing_function=self.bleu_smoothing)
            bleu2 = sentence_bleu(ref_tokens, pred_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=self.bleu_smoothing)
            bleu3 = sentence_bleu(ref_tokens, pred_tokens, weights=(0.33, 0.33, 0.33, 0), smoothing_function=self.bleu_smoothing)
            bleu4 = sentence_bleu(ref_tokens, pred_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=self.bleu_smoothing)
            
            bleu_scores['bleu1'].append(bleu1)
            bleu_scores['bleu2'].append(bleu2)
            bleu_scores['bleu3'].append(bleu3)
            bleu_scores['bleu4'].append(bleu4)
        
        # 计算平均分数
        return {key: np.mean(values) for key, values in bleu_scores.items()}
    
    def compute_rouge(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """计算ROUGE分数"""
        if not HAS_ROUGE:
            self.logger.warning("rouge-score not available, returning zero ROUGE scores")
            return {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}
        
        rouge_scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}
        
        for pred, ref in zip(predictions, references):
            scores = self.rouge_scorer.score(ref, pred)
            rouge_scores['rouge1'].append(scores['rouge1'].fmeasure)
            rouge_scores['rouge2'].append(scores['rouge2'].fmeasure)
            rouge_scores['rougeL'].append(scores['rougeL'].fmeasure)
        
        return {key: np.mean(values) for key, values in rouge_scores.items()}
    
    def compute_exact_match(self, predictions: List[str], references: List[str]) -> float:
        """计算精确匹配率"""
        exact_matches = []
        for pred, ref in zip(predictions, references):
            # 标准化文本（去除首尾空格，转小写）
            pred_norm = pred.strip().lower()
            ref_norm = ref.strip().lower()
            exact_matches.append(pred_norm == ref_norm)
        
        return np.mean(exact_matches)
    
    def compute_f1_score(self, predictions: List[str], references: List[str]) -> float:
        """计算token级别的F1分数"""
        f1_scores = []
        
        for pred, ref in zip(predictions, references):
            pred_tokens = set(pred.lower().split())
            ref_tokens = set(ref.lower().split())
            
            if len(pred_tokens) == 0 and len(ref_tokens) == 0:
                f1_scores.append(1.0)
            elif len(pred_tokens) == 0 or len(ref_tokens) == 0:
                f1_scores.append(0.0)
            else:
                common_tokens = pred_tokens & ref_tokens
                precision = len(common_tokens) / len(pred_tokens)
                recall = len(common_tokens) / len(ref_tokens)
                
                if precision + recall == 0:
                    f1_scores.append(0.0)
                else:
                    f1 = 2 * precision * recall / (precision + recall)
                    f1_scores.append(f1)
        
        return np.mean(f1_scores)


class VisionMetrics:
    """视觉任务评测指标"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def compute_top_k_accuracy(self, logits: torch.Tensor, targets: torch.Tensor, 
                              k_values: List[int] = [1, 5]) -> Dict[str, float]:
        """计算Top-K准确率"""
        batch_size = targets.size(0)
        results = {}
        
        # 获取top-k预测
        _, top_pred = logits.topk(max(k_values), dim=1, largest=True, sorted=True)
        
        # 扩展targets以便比较
        targets_expanded = targets.view(-1, 1).expand_as(top_pred)
        
        for k in k_values:
            # 检查target是否在top-k中
            correct_k = top_pred[:, :k].eq(targets_expanded[:, :k]).sum(dim=1)
            correct_k = correct_k.float().sum(0, keepdim=True)
            accuracy_k = correct_k / batch_size
            results[f'top{k}_accuracy'] = accuracy_k.item()
        
        return results
    
    def compute_map(self, predictions: torch.Tensor, targets: torch.Tensor, 
                   num_classes: Optional[int] = None) -> float:
        """计算mAP (mean Average Precision)"""
        if not HAS_SKLEARN:
            self.logger.warning("sklearn not available, returning zero mAP")
            return 0.0
        
        predictions_np = predictions.cpu().numpy()
        targets_np = targets.cpu().numpy()
        
        if num_classes is None:
            num_classes = targets_np.shape[1]
        
        # 计算每个类别的AP
        aps = []
        for i in range(num_classes):
            if targets_np[:, i].sum() > 0:  # 只计算有正样本的类别
                ap = average_precision_score(targets_np[:, i], predictions_np[:, i])
                aps.append(ap)
        
        return np.mean(aps) if aps else 0.0
    
    def compute_iou(self, pred_masks: torch.Tensor, target_masks: torch.Tensor, 
                   num_classes: int, ignore_index: int = 255) -> Dict[str, float]:
        """计算IoU和mIoU"""
        # 确保pred_masks是类别索引
        if pred_masks.dim() > target_masks.dim():
            pred_masks = pred_masks.argmax(dim=1)
        
        pred_masks = pred_masks.cpu().numpy()
        target_masks = target_masks.cpu().numpy()
        
        ious = []
        valid_classes = 0
        
        for cls in range(num_classes):
            if cls == ignore_index:
                continue
                
            pred_cls = (pred_masks == cls)
            target_cls = (target_masks == cls)
            
            intersection = np.logical_and(pred_cls, target_cls).sum()
            union = np.logical_or(pred_cls, target_cls).sum()
            
            if union > 0:
                iou = intersection / union
                ious.append(iou)
                valid_classes += 1
        
        miou = np.mean(ious) if ious else 0.0
        
        return {
            'miou': miou,
            'valid_classes': valid_classes,
            'class_ious': ious
        }


class MultimodalMetrics:
    """多模态任务评测指标"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def compute_retrieval_metrics(self, similarity_matrix: torch.Tensor, 
                                k_values: List[int] = [1, 5, 10]) -> Dict[str, float]:
        """计算检索指标 (Recall@K)"""
        batch_size = similarity_matrix.size(0)
        
        # 计算排序
        _, indices = similarity_matrix.sort(descending=True, dim=1)
        
        # 正确答案的排名（对角线元素）
        ranks = []
        for i in range(batch_size):
            rank = (indices[i] == i).nonzero(as_tuple=True)[0].item() + 1
            ranks.append(rank)
        
        ranks = np.array(ranks)
        
        # 计算Recall@K
        results = {}
        for k in k_values:
            recall_k = np.mean(ranks <= k)
            results[f'recall@{k}'] = recall_k
        
        # 计算median rank和mean rank
        results['median_rank'] = np.median(ranks)
        results['mean_rank'] = np.mean(ranks)
        
        return results
    
    def compute_vqa_accuracy(self, predictions: List[str], 
                           references: List[List[str]]) -> float:
        """计算VQA准确率（考虑多个参考答案）"""
        correct = 0
        total = len(predictions)
        
        for pred, ref_list in zip(predictions, references):
            pred_norm = pred.strip().lower()
            
            # 检查是否与任一参考答案匹配
            for ref in ref_list:
                ref_norm = ref.strip().lower()
                if pred_norm == ref_norm:
                    correct += 1
                    break
        
        return correct / total if total > 0 else 0.0


class LongContextMetrics:
    """长上下文任务评测指标"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def compute_distance_performance_curve(self, 
                                         results: List[Dict[str, Any]],
                                         distance_key: str = 'distance',
                                         performance_key: str = 'accuracy') -> Dict[str, Any]:
        """计算距离-性能曲线"""
        
        # 按距离分组
        distance_groups = defaultdict(list)
        for result in results:
            distance = result.get(distance_key, 0)
            performance = result.get(performance_key, 0)
            distance_groups[distance].append(performance)
        
        # 计算每个距离的平均性能
        distance_curve = {}
        for distance, performances in distance_groups.items():
            distance_curve[distance] = {
                'mean_performance': np.mean(performances),
                'std_performance': np.std(performances),
                'count': len(performances)
            }
        
        # 计算整体统计
        all_distances = list(distance_curve.keys())
        all_performances = [distance_curve[d]['mean_performance'] for d in all_distances]
        
        analysis = {
            'distance_curve': distance_curve,
            'correlation': np.corrcoef(all_distances, all_performances)[0, 1] if len(all_distances) > 1 else 0,
            'performance_drop': max(all_performances) - min(all_performances) if all_performances else 0,
            'distance_range': (min(all_distances), max(all_distances)) if all_distances else (0, 0)
        }
        
        return analysis
    
    def compute_attention_distance_response(self, 
                                          attention_weights: torch.Tensor,
                                          positions: torch.Tensor) -> Dict[str, float]:
        """计算注意力距离响应"""
        
        # attention_weights: [batch, heads, seq_len, seq_len]
        # positions: [batch, seq_len] - token positions
        
        batch_size, num_heads, seq_len, _ = attention_weights.shape
        
        # 计算位置距离矩阵
        pos_expanded = positions.unsqueeze(-1)  # [batch, seq_len, 1]
        distance_matrix = torch.abs(pos_expanded - pos_expanded.transpose(-2, -1))  # [batch, seq_len, seq_len]
        
        # 展平以便分析
        attention_flat = attention_weights.mean(dim=1).flatten()  # 平均所有头
        distance_flat = distance_matrix.unsqueeze(1).expand(-1, num_heads, -1, -1).flatten()
        
        # 按距离区间统计注意力权重
        max_distance = distance_flat.max().item()
        distance_bins = torch.linspace(0, max_distance, 20)
        
        attention_by_distance = {}
        for i in range(len(distance_bins) - 1):
            bin_start = distance_bins[i]
            bin_end = distance_bins[i + 1]
            
            mask = (distance_flat >= bin_start) & (distance_flat < bin_end)
            if mask.sum() > 0:
                avg_attention = attention_flat[mask].mean().item()
                attention_by_distance[f'distance_{bin_start:.1f}-{bin_end:.1f}'] = avg_attention
        
        # 计算衰减指标
        short_range_attention = attention_flat[distance_flat <= max_distance * 0.1].mean().item()
        long_range_attention = attention_flat[distance_flat >= max_distance * 0.8].mean().item()
        
        return {
            'attention_by_distance': attention_by_distance,
            'short_range_attention': short_range_attention,
            'long_range_attention': long_range_attention,
            'attention_decay_ratio': long_range_attention / short_range_attention if short_range_attention > 0 else 0
        }


class MetricAggregator:
    """指标聚合器 - 统一管理所有评测指标"""
    
    def __init__(self):
        self.text_metrics = TextMetrics()
        self.vision_metrics = VisionMetrics()
        self.multimodal_metrics = MultimodalMetrics()
        self.long_context_metrics = LongContextMetrics()
        
        self.logger = logging.getLogger(__name__)
    
    def compute_all_metrics(self, task_type: str, **kwargs) -> Dict[str, Any]:
        """根据任务类型计算相应指标"""
        
        if task_type == 'language_modeling':
            return self._compute_lm_metrics(**kwargs)
        elif task_type == 'text_generation':
            return self._compute_text_generation_metrics(**kwargs)
        elif task_type == 'image_classification':
            return self._compute_classification_metrics(**kwargs)
        elif task_type == 'object_detection':
            return self._compute_detection_metrics(**kwargs)
        elif task_type == 'semantic_segmentation':
            return self._compute_segmentation_metrics(**kwargs)
        elif task_type == 'image_text_retrieval':
            return self._compute_retrieval_metrics(**kwargs)
        elif task_type == 'vqa':
            return self._compute_vqa_metrics(**kwargs)
        elif task_type == 'long_context':
            return self._compute_long_context_metrics(**kwargs)
        else:
            self.logger.warning(f"Unknown task type: {task_type}")
            return {}
    
    def _compute_lm_metrics(self, logits: torch.Tensor, targets: torch.Tensor, **kwargs) -> Dict[str, float]:
        """语言建模指标"""
        perplexity = self.text_metrics.compute_perplexity(logits, targets)
        accuracy = self.vision_metrics.compute_top_k_accuracy(logits, targets, k_values=[1])
        
        return {
            'perplexity': perplexity,
            **accuracy
        }
    
    def _compute_text_generation_metrics(self, predictions: List[str], references: List[str], **kwargs) -> Dict[str, float]:
        """文本生成指标"""
        metrics = {}
        
        # 基础指标
        metrics['exact_match'] = self.text_metrics.compute_exact_match(predictions, references)
        metrics['f1_score'] = self.text_metrics.compute_f1_score(predictions, references)
        
        # BLEU指标
        bleu_scores = self.text_metrics.compute_bleu(predictions, references)
        metrics.update(bleu_scores)
        
        # ROUGE指标
        rouge_scores = self.text_metrics.compute_rouge(predictions, references)
        metrics.update(rouge_scores)
        
        return metrics
    
    def _compute_classification_metrics(self, logits: torch.Tensor, targets: torch.Tensor, **kwargs) -> Dict[str, float]:
        """图像分类指标"""
        return self.vision_metrics.compute_top_k_accuracy(logits, targets, k_values=[1, 5])
    
    def _compute_detection_metrics(self, predictions: torch.Tensor, targets: torch.Tensor, **kwargs) -> Dict[str, float]:
        """目标检测指标"""
        num_classes = kwargs.get('num_classes', predictions.size(-1))
        map_score = self.vision_metrics.compute_map(predictions, targets, num_classes)
        
        return {'map': map_score}
    
    def _compute_segmentation_metrics(self, predictions: torch.Tensor, targets: torch.Tensor, **kwargs) -> Dict[str, Any]:
        """语义分割指标"""
        num_classes = kwargs.get('num_classes', predictions.max().item() + 1)
        return self.vision_metrics.compute_iou(predictions, targets, num_classes)
    
    def _compute_retrieval_metrics(self, similarity_matrix: torch.Tensor, **kwargs) -> Dict[str, float]:
        """检索指标"""
        return self.multimodal_metrics.compute_retrieval_metrics(similarity_matrix)
    
    def _compute_vqa_metrics(self, predictions: List[str], references: List[List[str]], **kwargs) -> Dict[str, float]:
        """VQA指标"""
        accuracy = self.multimodal_metrics.compute_vqa_accuracy(predictions, references)
        return {'vqa_accuracy': accuracy}
    
    def _compute_long_context_metrics(self, results: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        """长上下文指标"""
        return self.long_context_metrics.compute_distance_performance_curve(results)


# 导出主要类
__all__ = [
    'TextMetrics',
    'VisionMetrics', 
    'MultimodalMetrics',
    'LongContextMetrics',
    'MetricAggregator'
]