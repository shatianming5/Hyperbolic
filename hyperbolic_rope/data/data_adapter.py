"""
数据格式适配器

解决DataFactory与模型之间的接口不匹配问题：
- 统一数据格式标准化
- 多模态数据格式转换
- 批处理格式适配
- 类型安全检查
"""

import torch
from torch.utils.data import DataLoader, Dataset
from typing import Dict, Any, List, Optional, Union, TypedDict, Protocol
import warnings
from abc import ABC, abstractmethod
from enum import Enum

# 导入PIL用于图像处理
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    warnings.warn("PIL not available, image processing will be limited")


class DataModality(Enum):
    """数据模态类型"""
    TEXT = "text"
    VISION = "vision"
    MULTIMODAL = "multimodal"


class StandardBatch(TypedDict, total=False):
    """标准化的批数据格式"""
    # 基础信息
    batch_size: int
    modality: str
    
    # 文本相关
    input_ids: torch.Tensor          # (batch_size, seq_len)
    attention_mask: torch.Tensor     # (batch_size, seq_len)
    token_type_ids: Optional[torch.Tensor]  # (batch_size, seq_len)
    
    # 视觉相关
    pixel_values: torch.Tensor       # (batch_size, channels, height, width)
    
    # 标签
    labels: torch.Tensor            # (batch_size,) 或 (batch_size, seq_len)
    
    # 元数据
    metadata: Dict[str, Any]


class DataProcessor(ABC):
    """数据处理器接口"""
    
    @abstractmethod
    def process_batch(self, batch: Any) -> StandardBatch:
        """处理原始批数据为标准格式"""
        pass
    
    @abstractmethod
    def can_handle(self, batch: Any) -> bool:
        """检查是否能处理此类型的批数据"""
        pass


class TextDataProcessor(DataProcessor):
    """文本数据处理器"""
    
    def can_handle(self, batch: Any) -> bool:
        """检查是否为文本数据"""
        if isinstance(batch, dict):
            # 常见的文本数据字段
            text_fields = {'input_ids', 'text', 'sentence', 'content'}
            return bool(text_fields.intersection(batch.keys()))
        return False
    
    def process_batch(self, batch: Any) -> StandardBatch:
        """处理文本批数据"""
        if not isinstance(batch, dict):
            raise ValueError(f"期望字典格式的批数据，得到: {type(batch)}")
        
        # 标准化处理
        standard_batch = StandardBatch()
        standard_batch['modality'] = DataModality.TEXT.value
        
        # 处理input_ids
        if 'input_ids' in batch:
            standard_batch['input_ids'] = self._ensure_tensor(batch['input_ids'])
        elif 'text' in batch:
            # 如果只有原始文本，需要tokenization（这里简化处理）
            warnings.warn("检测到原始文本，需要预先tokenization")
            # 在实际实现中应该调用tokenizer
        
        # 处理attention_mask
        if 'attention_mask' in batch:
            standard_batch['attention_mask'] = self._ensure_tensor(batch['attention_mask'])
        elif 'input_ids' in standard_batch:
            # 自动生成attention_mask
            standard_batch['attention_mask'] = self._generate_attention_mask(
                standard_batch['input_ids']
            )
        
        # 处理标签
        if 'labels' in batch:
            standard_batch['labels'] = self._ensure_tensor(batch['labels'])
        elif 'label' in batch:
            standard_batch['labels'] = self._ensure_tensor(batch['label'])
        
        # 批尺寸
        if 'input_ids' in standard_batch:
            standard_batch['batch_size'] = standard_batch['input_ids'].shape[0]
        
        # 元数据
        metadata = {}
        for key, value in batch.items():
            if key not in {'input_ids', 'attention_mask', 'labels', 'label'}:
                metadata[key] = value
        standard_batch['metadata'] = metadata
        
        return standard_batch
    
    def _ensure_tensor(self, data: Any) -> torch.Tensor:
        """确保数据是tensor格式"""
        if isinstance(data, torch.Tensor):
            return data
        elif isinstance(data, (list, tuple)):
            return torch.tensor(data)
        else:
            raise ValueError(f"无法转换为tensor: {type(data)}")
    
    def _generate_attention_mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        """生成attention mask（假设0为padding）"""
        return (input_ids != 0).long()


class VisionDataProcessor(DataProcessor):
    """视觉数据处理器"""
    
    def can_handle(self, batch: Any) -> bool:
        """检查是否为视觉数据"""
        if isinstance(batch, dict):
            # 常见的视觉数据字段
            vision_fields = {'pixel_values', 'images', 'image', 'img'}
            return bool(vision_fields.intersection(batch.keys()))
        return False
    
    def process_batch(self, batch: Any) -> StandardBatch:
        """处理视觉批数据"""
        if not isinstance(batch, dict):
            raise ValueError(f"期望字典格式的批数据，得到: {type(batch)}")
        
        standard_batch = StandardBatch()
        standard_batch['modality'] = DataModality.VISION.value
        
        # 处理图像数据
        if 'pixel_values' in batch:
            standard_batch['pixel_values'] = self._ensure_tensor(batch['pixel_values'])
        elif 'images' in batch:
            standard_batch['pixel_values'] = self._process_images(batch['images'])
        elif 'image' in batch:
            # 单张图像
            images = batch['image'] if isinstance(batch['image'], list) else [batch['image']]
            standard_batch['pixel_values'] = self._process_images(images)
        
        # 处理标签
        if 'labels' in batch:
            standard_batch['labels'] = self._ensure_tensor(batch['labels'])
        elif 'targets' in batch:
            standard_batch['labels'] = self._ensure_tensor(batch['targets'])
        
        # 批尺寸
        if 'pixel_values' in standard_batch:
            standard_batch['batch_size'] = standard_batch['pixel_values'].shape[0]
        
        # 元数据
        metadata = {}
        for key, value in batch.items():
            if key not in {'pixel_values', 'images', 'image', 'labels', 'targets'}:
                metadata[key] = value
        standard_batch['metadata'] = metadata
        
        return standard_batch
    
    def _ensure_tensor(self, data: Any) -> torch.Tensor:
        """确保数据是tensor格式"""
        if isinstance(data, torch.Tensor):
            return data
        elif isinstance(data, (list, tuple)):
            return torch.tensor(data)
        else:
            raise ValueError(f"无法转换为tensor: {type(data)}")
    
    def _process_images(self, images: List[Any]) -> torch.Tensor:
        """处理图像列表"""
        if not HAS_PIL:
            raise RuntimeError("PIL不可用，无法处理图像")
        
        processed_images = []
        for img in images:
            if isinstance(img, torch.Tensor):
                processed_images.append(img)
            elif isinstance(img, Image.Image):
                # 简单的PIL图像转tensor（实际应该用预处理管道）
                warnings.warn("检测到PIL图像，使用简化转换。建议预先预处理。")
                # 这里应该调用适当的图像预处理器
                img_tensor = torch.randn(3, 224, 224)  # 占位符
                processed_images.append(img_tensor)
            else:
                raise ValueError(f"不支持的图像类型: {type(img)}")
        
        return torch.stack(processed_images)


class MultimodalDataProcessor(DataProcessor):
    """多模态数据处理器"""
    
    def __init__(self):
        self.text_processor = TextDataProcessor()
        self.vision_processor = VisionDataProcessor()
    
    def can_handle(self, batch: Any) -> bool:
        """检查是否为多模态数据"""
        if isinstance(batch, dict):
            has_text = self.text_processor.can_handle(batch)
            has_vision = self.vision_processor.can_handle(batch)
            return has_text and has_vision
        return False
    
    def process_batch(self, batch: Any) -> StandardBatch:
        """处理多模态批数据"""
        if not isinstance(batch, dict):
            raise ValueError(f"期望字典格式的批数据，得到: {type(batch)}")
        
        # 分别处理文本和视觉部分
        text_batch = self.text_processor.process_batch(batch)
        vision_batch = self.vision_processor.process_batch(batch)
        
        # 合并处理结果
        standard_batch = StandardBatch()
        standard_batch['modality'] = DataModality.MULTIMODAL.value
        
        # 复制文本字段
        for key in ['input_ids', 'attention_mask', 'token_type_ids']:
            if key in text_batch:
                standard_batch[key] = text_batch[key]
        
        # 复制视觉字段
        if 'pixel_values' in vision_batch:
            standard_batch['pixel_values'] = vision_batch['pixel_values']
        
        # 处理标签（优先使用文本处理器的结果）
        if 'labels' in text_batch:
            standard_batch['labels'] = text_batch['labels']
        elif 'labels' in vision_batch:
            standard_batch['labels'] = vision_batch['labels']
        
        # 批尺寸检查
        text_batch_size = text_batch.get('batch_size', 0)
        vision_batch_size = vision_batch.get('batch_size', 0)
        
        if text_batch_size != vision_batch_size:
            warnings.warn(f"多模态数据批尺寸不匹配: text={text_batch_size}, vision={vision_batch_size}")
        
        standard_batch['batch_size'] = max(text_batch_size, vision_batch_size)
        
        # 合并元数据
        standard_batch['metadata'] = {
            **text_batch.get('metadata', {}),
            **vision_batch.get('metadata', {})
        }
        
        return standard_batch


class DataAdapter:
    """
    数据适配器主类
    
    解决DataFactory与模型之间的接口不匹配问题
    """
    
    def __init__(self):
        self.processors = [
            MultimodalDataProcessor(),  # 优先检查多模态
            TextDataProcessor(),
            VisionDataProcessor()
        ]
    
    def adapt_dataloader_dict(self, 
                            dataloader_dict: Dict[str, DataLoader],
                            target_modality: Optional[DataModality] = None) -> DataLoader:
        """
        将DataFactory返回的DataLoader字典转换为单个标准化DataLoader
        
        Args:
            dataloader_dict: DataFactory返回的DataLoader字典
            target_modality: 目标模态类型
            
        Returns:
            标准化的单个DataLoader
        """
        if len(dataloader_dict) == 0:
            raise ValueError("空的DataLoader字典")
        
        if len(dataloader_dict) == 1:
            # 只有一个DataLoader，直接包装
            dataloader = next(iter(dataloader_dict.values()))
            return self._wrap_dataloader(dataloader, target_modality)
        
        else:
            # 多个DataLoader，需要合并策略
            warnings.warn(f"检测到{len(dataloader_dict)}个DataLoader，使用第一个")
            first_dataloader = next(iter(dataloader_dict.values()))
            return self._wrap_dataloader(first_dataloader, target_modality)
    
    def _wrap_dataloader(self, 
                        original_dataloader: DataLoader,
                        target_modality: Optional[DataModality] = None) -> DataLoader:
        """包装DataLoader以提供标准化输出"""
        
        # 创建适配数据集
        adapted_dataset = AdaptedDataset(
            original_dataloader.dataset,
            self.processors,
            target_modality
        )
        
        # 保持原DataLoader的其他参数
        return DataLoader(
            dataset=adapted_dataset,
            batch_size=original_dataloader.batch_size,
            shuffle=False,  # 已经在原DataLoader中处理了
            num_workers=0,  # 避免多进程冲突
            collate_fn=self._collate_standard_batch,
            drop_last=original_dataloader.drop_last
        )
    
    def _collate_standard_batch(self, batch_list: List[StandardBatch]) -> StandardBatch:
        """标准批数据的collate函数"""
        if not batch_list:
            return StandardBatch()
        
        # 合并同类型字段
        merged_batch = StandardBatch()
        merged_batch['modality'] = batch_list[0]['modality']
        merged_batch['batch_size'] = len(batch_list)
        
        # 合并tensor字段
        tensor_fields = ['input_ids', 'attention_mask', 'token_type_ids', 'pixel_values', 'labels']
        
        for field in tensor_fields:
            if field in batch_list[0]:
                tensors = [batch[field] for batch in batch_list if field in batch]
                if tensors:
                    try:
                        merged_batch[field] = torch.stack(tensors)
                    except RuntimeError as e:
                        warnings.warn(f"无法stack {field}: {e}")
        
        # 合并元数据
        merged_metadata = {}
        for batch in batch_list:
            if 'metadata' in batch:
                merged_metadata.update(batch['metadata'])
        merged_batch['metadata'] = merged_metadata
        
        return merged_batch


class AdaptedDataset(Dataset):
    """适配后的数据集"""
    
    def __init__(self, 
                 original_dataset: Dataset,
                 processors: List[DataProcessor],
                 target_modality: Optional[DataModality] = None):
        self.original_dataset = original_dataset
        self.processors = processors
        self.target_modality = target_modality
    
    def __len__(self):
        return len(self.original_dataset)
    
    def __getitem__(self, index) -> StandardBatch:
        # 获取原始数据
        raw_item = self.original_dataset[index]
        
        # 寻找合适的处理器
        for processor in self.processors:
            if processor.can_handle(raw_item):
                try:
                    return processor.process_batch(raw_item)
                except Exception as e:
                    warnings.warn(f"处理器 {type(processor).__name__} 失败: {e}")
                    continue
        
        # 如果没有处理器能处理，返回空的标准批
        warnings.warn(f"没有找到合适的处理器处理数据: {type(raw_item)}")
        return StandardBatch(modality="unknown", batch_size=1, metadata={'raw_item': raw_item})


# 便捷函数
def adapt_data_factory_output(dataloader_dict: Dict[str, DataLoader],
                             target_modality: Optional[str] = None) -> DataLoader:
    """
    便捷函数：适配DataFactory输出
    
    Args:
        dataloader_dict: DataFactory.create_dataloader_for_experiment()的输出
        target_modality: 目标模态类型 ("text", "vision", "multimodal")
        
    Returns:
        标准化的DataLoader
    """
    adapter = DataAdapter()
    modality = DataModality(target_modality) if target_modality else None
    return adapter.adapt_dataloader_dict(dataloader_dict, modality)


# 导出
__all__ = [
    'StandardBatch',
    'DataModality', 
    'DataAdapter',
    'TextDataProcessor',
    'VisionDataProcessor', 
    'MultimodalDataProcessor',
    'adapt_data_factory_output'
]