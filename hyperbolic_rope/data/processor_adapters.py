"""
预处理器适配层
将现有预处理器的输出转换为UnifiedBatch格式，实现零风险的格式标准化
"""

import torch
import warnings
from typing import Dict, Any, List, Optional, Union, Callable
from abc import ABC, abstractmethod
import logging
from pathlib import Path

from .unified_batch import UnifiedBatch, DataModality, BatchValidationLevel
from .preprocessing import TextPreprocessor, ImagePreprocessor, MultimodalPreprocessor


class ProcessorAdapterError(Exception):
    """预处理器适配异常"""
    pass


class BaseProcessorAdapter(ABC):
    """预处理器适配器基类"""
    
    def __init__(self, 
                 original_processor: Any,
                 validation_level: BatchValidationLevel = BatchValidationLevel.BASIC):
        self.original_processor = original_processor
        self.validation_level = validation_level
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # 性能统计
        self.conversion_stats = {
            'total_conversions': 0,
            'successful_conversions': 0,
            'failed_conversions': 0,
            'fallback_conversions': 0
        }
    
    @abstractmethod
    def adapt_output(self, 
                    processor_output: Any, 
                    dataset_name: str = "unknown",
                    **kwargs) -> UnifiedBatch:
        """
        适配预处理器输出为UnifiedBatch格式
        
        Args:
            processor_output: 原预处理器的输出
            dataset_name: 数据集名称
            **kwargs: 额外参数
            
        Returns:
            UnifiedBatch格式的数据
        """
        pass
    
    @abstractmethod
    def get_supported_output_types(self) -> List[type]:
        """获取支持的输出类型"""
        pass
    
    def get_conversion_stats(self) -> Dict[str, Any]:
        """获取转换统计信息"""
        total = self.conversion_stats['total_conversions']
        if total == 0:
            success_rate = 0.0
        else:
            success_rate = self.conversion_stats['successful_conversions'] / total * 100
        
        return {
            **self.conversion_stats,
            'success_rate': success_rate,
            'has_failures': self.conversion_stats['failed_conversions'] > 0,
            'uses_fallback': self.conversion_stats['fallback_conversions'] > 0
        }


class TextProcessorAdapter(BaseProcessorAdapter):
    """文本预处理器适配器"""
    
    def __init__(self, 
                 text_processor: TextPreprocessor,
                 validation_level: BatchValidationLevel = BatchValidationLevel.BASIC):
        super().__init__(text_processor, validation_level)
        
        # 检查tokenizer可用性
        self.has_tokenizer = hasattr(text_processor, 'tokenizer') and text_processor.tokenizer is not None
        
        if not self.has_tokenizer:
            warnings.warn("TextPreprocessor缺少tokenizer，某些功能可能受限")
    
    def adapt_output(self, 
                    processor_output: Union[Dict[str, Any], List[str], str], 
                    dataset_name: str = "text_data",
                    **kwargs) -> UnifiedBatch:
        """
        适配文本预处理器输出
        
        支持的输入格式：
        1. tokenizer输出: {'input_ids': tensor, 'attention_mask': tensor, ...}
        2. 原始文本: 单个字符串或字符串列表
        3. 复杂字典: 包含text字段的字典
        """
        self.conversion_stats['total_conversions'] += 1
        
        try:
            # 情况1: 已经是tokenized的输出
            if isinstance(processor_output, dict) and 'input_ids' in processor_output:
                return self._adapt_tokenized_output(processor_output, dataset_name, **kwargs)
            
            # 情况2: 原始文本数据
            elif isinstance(processor_output, (str, list)):
                return self._adapt_raw_text(processor_output, dataset_name, **kwargs)
            
            # 情况3: 包含text字段的字典
            elif isinstance(processor_output, dict) and 'text' in processor_output:
                return self._adapt_text_dict(processor_output, dataset_name, **kwargs)
            
            # 情况4: 其他格式 - 尝试通用适配
            else:
                return self._adapt_generic_output(processor_output, dataset_name, **kwargs)
                
        except Exception as e:
            self.conversion_stats['failed_conversions'] += 1
            self.logger.error(f"文本适配失败: {e}")
            raise ProcessorAdapterError(f"无法适配文本预处理器输出: {e}") from e
    
    def _adapt_tokenized_output(self, 
                               tokenized_output: Dict[str, torch.Tensor], 
                               dataset_name: str,
                               **kwargs) -> UnifiedBatch:
        """适配已tokenized的输出"""
        # 验证必需字段
        if 'input_ids' not in tokenized_output:
            raise ValueError("tokenized输出缺少input_ids字段")
        
        input_ids = tokenized_output['input_ids']
        
        # 确保是2D张量
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        elif input_ids.dim() != 2:
            raise ValueError(f"input_ids期望1或2维，得到{input_ids.dim()}维")
        
        # 提取其他字段
        attention_mask = tokenized_output.get('attention_mask')
        if attention_mask is not None and attention_mask.dim() == 1:
            attention_mask = attention_mask.unsqueeze(0)
        
        token_type_ids = tokenized_output.get('token_type_ids')
        if token_type_ids is not None and token_type_ids.dim() == 1:
            token_type_ids = token_type_ids.unsqueeze(0)
        
        labels = tokenized_output.get('labels')
        if labels is not None and labels.dim() == 1:
            labels = labels.unsqueeze(0)
        
        batch_size = input_ids.size(0)
        sequence_length = input_ids.size(1)
        
        # 创建UnifiedBatch
        unified_batch = UnifiedBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            labels=labels,
            batch_size=batch_size,
            modality=DataModality.TEXT.value,
            dataset_name=dataset_name,
            sequence_length=sequence_length,
            _validation_level=self.validation_level,
            metadata={
                'adaptation_source': 'tokenized_output',
                'original_keys': list(tokenized_output.keys()),
                **kwargs
            }
        )
        
        self.conversion_stats['successful_conversions'] += 1
        return unified_batch
    
    def _adapt_raw_text(self, 
                       raw_text: Union[str, List[str]], 
                       dataset_name: str,
                       **kwargs) -> UnifiedBatch:
        """适配原始文本"""
        if not self.has_tokenizer:
            raise ProcessorAdapterError("无法处理原始文本：TextPreprocessor缺少tokenizer")
        
        # 标准化为列表格式
        if isinstance(raw_text, str):
            texts = [raw_text]
        else:
            texts = list(raw_text)
        
        # 使用原预处理器进行tokenization
        try:
            tokenized = self.original_processor.tokenize(texts, return_tensors='pt')
        except Exception as e:
            raise ProcessorAdapterError(f"tokenization失败: {e}") from e
        
        # 递归调用处理tokenized输出
        return self._adapt_tokenized_output(tokenized, dataset_name, 
                                          original_texts=texts, **kwargs)
    
    def _adapt_text_dict(self, 
                        text_dict: Dict[str, Any], 
                        dataset_name: str,
                        **kwargs) -> UnifiedBatch:
        """适配包含text字段的字典"""
        # 提取文本内容
        texts = text_dict['text']
        
        # 检查是否有标签或其他信息
        labels_data = text_dict.get('labels') or text_dict.get('target')
        
        # 处理文本
        unified_batch = self._adapt_raw_text(texts, dataset_name, **kwargs)
        
        # 添加标签（如果有）
        if labels_data is not None:
            if torch.is_tensor(labels_data):
                labels_tensor = labels_data
            else:
                # 尝试转换为张量
                try:
                    labels_tensor = torch.tensor(labels_data)
                except Exception:
                    self.logger.warning(f"无法转换标签为张量: {labels_data}")
                    labels_tensor = None
            
            if labels_tensor is not None:
                # 确保标签维度正确
                if labels_tensor.dim() == 0:
                    labels_tensor = labels_tensor.unsqueeze(0)
                elif labels_tensor.dim() == 1 and labels_tensor.size(0) != unified_batch.batch_size:
                    # 可能是序列标签
                    if labels_tensor.size(0) == unified_batch.sequence_length:
                        labels_tensor = labels_tensor.unsqueeze(0)
                
                unified_batch.labels = labels_tensor
        
        # 更新metadata
        unified_batch.metadata.update({
            'adaptation_source': 'text_dict',
            'original_keys': list(text_dict.keys()),
            'has_labels': labels_data is not None
        })
        
        return unified_batch
    
    def _adapt_generic_output(self, 
                            generic_output: Any, 
                            dataset_name: str,
                            **kwargs) -> UnifiedBatch:
        """通用适配 - 最后的尝试"""
        self.conversion_stats['fallback_conversions'] += 1
        
        # 尝试转换为字符串
        try:
            if hasattr(generic_output, '__str__'):
                text_content = str(generic_output)
                return self._adapt_raw_text(text_content, dataset_name, 
                                          fallback_conversion=True, **kwargs)
        except Exception:
            pass
        
        # 完全无法处理
        raise ProcessorAdapterError(
            f"无法适配输出类型 {type(generic_output)}。"
            f"支持的类型: {self.get_supported_output_types()}"
        )
    
    def get_supported_output_types(self) -> List[type]:
        """获取支持的输出类型"""
        return [dict, str, list]


class ImageProcessorAdapter(BaseProcessorAdapter):
    """图像预处理器适配器"""
    
    def __init__(self, 
                 image_processor: ImagePreprocessor,
                 validation_level: BatchValidationLevel = BatchValidationLevel.BASIC):
        super().__init__(image_processor, validation_level)
    
    def adapt_output(self, 
                    processor_output: Union[torch.Tensor, Dict[str, Any], List], 
                    dataset_name: str = "vision_data",
                    **kwargs) -> UnifiedBatch:
        """
        适配图像预处理器输出
        
        支持的输入格式：
        1. 单个张量: 图像张量 (C, H, W) 或 (B, C, H, W)
        2. 字典格式: {'pixel_values': tensor, 'labels': tensor, ...}
        3. 多尺度字典: {size: tensor, ...}
        4. 列表格式: [tensor1, tensor2, ...]
        """
        self.conversion_stats['total_conversions'] += 1
        
        try:
            # 情况1: 单个张量
            if torch.is_tensor(processor_output):
                return self._adapt_tensor_output(processor_output, dataset_name, **kwargs)
            
            # 情况2: 字典格式
            elif isinstance(processor_output, dict):
                return self._adapt_dict_output(processor_output, dataset_name, **kwargs)
            
            # 情况3: 列表格式
            elif isinstance(processor_output, (list, tuple)):
                return self._adapt_list_output(processor_output, dataset_name, **kwargs)
            
            # 其他格式
            else:
                return self._adapt_generic_vision_output(processor_output, dataset_name, **kwargs)
                
        except Exception as e:
            self.conversion_stats['failed_conversions'] += 1
            self.logger.error(f"图像适配失败: {e}")
            raise ProcessorAdapterError(f"无法适配图像预处理器输出: {e}") from e
    
    def _adapt_tensor_output(self, 
                           tensor_output: torch.Tensor, 
                           dataset_name: str,
                           **kwargs) -> UnifiedBatch:
        """适配单个张量输出"""
        # 处理不同的张量维度
        if tensor_output.dim() == 3:  # (C, H, W) -> (1, C, H, W)
            pixel_values = tensor_output.unsqueeze(0)
            batch_size = 1
        elif tensor_output.dim() == 4:  # (B, C, H, W)
            pixel_values = tensor_output
            batch_size = tensor_output.size(0)
        elif tensor_output.dim() == 2:  # 可能是灰度图 (H, W) -> (1, 1, H, W)
            pixel_values = tensor_output.unsqueeze(0).unsqueeze(0)
            batch_size = 1
            warnings.warn("检测到2D张量，假设为灰度图像")
        else:
            raise ValueError(f"不支持的张量维度: {tensor_output.dim()}")
        
        unified_batch = UnifiedBatch(
            pixel_values=pixel_values,
            batch_size=batch_size,
            modality=DataModality.VISION.value,
            dataset_name=dataset_name,
            _validation_level=self.validation_level,
            metadata={
                'adaptation_source': 'tensor_output',
                'original_shape': tuple(tensor_output.shape),
                'channels': pixel_values.size(1),
                'height': pixel_values.size(2),
                'width': pixel_values.size(3),
                **kwargs
            }
        )
        
        self.conversion_stats['successful_conversions'] += 1
        return unified_batch
    
    def _adapt_dict_output(self, 
                          dict_output: Dict[str, Any], 
                          dataset_name: str,
                          **kwargs) -> UnifiedBatch:
        """适配字典输出"""
        pixel_values = None
        labels = None
        
        # 寻找图像数据
        if 'pixel_values' in dict_output:
            pixel_values = dict_output['pixel_values']
        elif 'image' in dict_output:
            pixel_values = dict_output['image']
        elif 'images' in dict_output:
            pixel_values = dict_output['images']
        else:
            # 寻找可能的图像张量
            for key, value in dict_output.items():
                if torch.is_tensor(value) and value.dim() >= 3:
                    pixel_values = value
                    self.logger.info(f"将键'{key}'识别为图像数据")
                    break
        
        if pixel_values is None:
            # 检查是否是多尺度输出
            if all(isinstance(k, int) and torch.is_tensor(v) for k, v in dict_output.items()):
                return self._adapt_multiscale_output(dict_output, dataset_name, **kwargs)
            else:
                raise ValueError("在字典输出中找不到图像数据")
        
        # 处理标签
        if 'labels' in dict_output:
            labels = dict_output['labels']
        elif 'label' in dict_output:
            labels = dict_output['label']
        elif 'targets' in dict_output:
            labels = dict_output['targets']
        
        # 确保pixel_values是正确的维度
        if pixel_values.dim() == 3:
            pixel_values = pixel_values.unsqueeze(0)
        
        batch_size = pixel_values.size(0)
        
        # 处理标签张量
        if labels is not None and not torch.is_tensor(labels):
            try:
                labels = torch.tensor(labels)
            except Exception:
                self.logger.warning(f"无法转换标签为张量: {labels}")
                labels = None
        
        unified_batch = UnifiedBatch(
            pixel_values=pixel_values,
            labels=labels,
            batch_size=batch_size,
            modality=DataModality.VISION.value,
            dataset_name=dataset_name,
            _validation_level=self.validation_level,
            metadata={
                'adaptation_source': 'dict_output',
                'original_keys': list(dict_output.keys()),
                'has_labels': labels is not None,
                **kwargs
            }
        )
        
        self.conversion_stats['successful_conversions'] += 1
        return unified_batch
    
    def _adapt_multiscale_output(self, 
                                multiscale_output: Dict[int, torch.Tensor], 
                                dataset_name: str,
                                **kwargs) -> UnifiedBatch:
        """适配多尺度输出"""
        # 选择最大尺度的图像作为主要图像
        sizes = list(multiscale_output.keys())
        max_size = max(sizes)
        pixel_values = multiscale_output[max_size]
        
        if pixel_values.dim() == 3:
            pixel_values = pixel_values.unsqueeze(0)
        
        batch_size = pixel_values.size(0)
        
        # 将其他尺度信息保存到metadata
        multiscale_info = {}
        for size, tensor in multiscale_output.items():
            multiscale_info[f'size_{size}'] = {
                'shape': tuple(tensor.shape),
                'selected': size == max_size
            }
        
        unified_batch = UnifiedBatch(
            pixel_values=pixel_values,
            batch_size=batch_size,
            modality=DataModality.VISION.value,
            dataset_name=dataset_name,
            _validation_level=self.validation_level,
            metadata={
                'adaptation_source': 'multiscale_output',
                'selected_size': max_size,
                'available_sizes': sizes,
                'multiscale_info': multiscale_info,
                **kwargs
            }
        )
        
        self.conversion_stats['successful_conversions'] += 1
        return unified_batch
    
    def _adapt_list_output(self, 
                          list_output: List[torch.Tensor], 
                          dataset_name: str,
                          **kwargs) -> UnifiedBatch:
        """适配列表输出"""
        if not list_output:
            raise ValueError("列表输出为空")
        
        # 尝试堆叠所有张量
        try:
            # 确保所有张量维度一致
            tensors = []
            for tensor in list_output:
                if tensor.dim() == 3:  # (C, H, W) -> (1, C, H, W)
                    tensors.append(tensor.unsqueeze(0))
                elif tensor.dim() == 4:  # 已经是 (B, C, H, W)
                    tensors.append(tensor)
                else:
                    raise ValueError(f"不支持的张量维度: {tensor.dim()}")
            
            pixel_values = torch.cat(tensors, dim=0)
            batch_size = pixel_values.size(0)
            
            unified_batch = UnifiedBatch(
                pixel_values=pixel_values,
                batch_size=batch_size,
                modality=DataModality.VISION.value,
                dataset_name=dataset_name,
                _validation_level=self.validation_level,
                metadata={
                    'adaptation_source': 'list_output',
                    'original_list_length': len(list_output),
                    'tensor_shapes': [tuple(t.shape) for t in list_output],
                    **kwargs
                }
            )
            
            self.conversion_stats['successful_conversions'] += 1
            return unified_batch
            
        except Exception as e:
            raise ProcessorAdapterError(f"无法合并列表中的张量: {e}") from e
    
    def _adapt_generic_vision_output(self, 
                                   generic_output: Any, 
                                   dataset_name: str,
                                   **kwargs) -> UnifiedBatch:
        """通用视觉输出适配"""
        self.conversion_stats['fallback_conversions'] += 1
        raise ProcessorAdapterError(
            f"无法适配视觉输出类型 {type(generic_output)}。"
            f"支持的类型: {self.get_supported_output_types()}"
        )
    
    def get_supported_output_types(self) -> List[type]:
        """获取支持的输出类型"""
        return [torch.Tensor, dict, list, tuple]


class MultimodalProcessorAdapter(BaseProcessorAdapter):
    """多模态预处理器适配器"""
    
    def __init__(self, 
                 multimodal_processor: MultimodalPreprocessor,
                 validation_level: BatchValidationLevel = BatchValidationLevel.BASIC):
        super().__init__(multimodal_processor, validation_level)
        
        # 创建子适配器
        if hasattr(multimodal_processor, 'text_processor'):
            self.text_adapter = TextProcessorAdapter(
                multimodal_processor.text_processor, validation_level
            )
        else:
            self.text_adapter = None
        
        if hasattr(multimodal_processor, 'image_processor'):
            self.image_adapter = ImageProcessorAdapter(
                multimodal_processor.image_processor, validation_level
            )
        else:
            self.image_adapter = None
    
    def adapt_output(self, 
                    processor_output: Dict[str, Any], 
                    dataset_name: str = "multimodal_data",
                    **kwargs) -> UnifiedBatch:
        """
        适配多模态预处理器输出
        
        支持的输入格式：
        1. 标准多模态: {'image': tensor, 'text_tokens': {...}, 'text': str, ...}
        2. 分离格式: {'pixel_values': tensor, 'input_ids': tensor, ...}
        3. 复杂嵌套: {'vision_output': {...}, 'text_output': {...}}
        """
        self.conversion_stats['total_conversions'] += 1
        
        try:
            if not isinstance(processor_output, dict):
                raise ValueError(f"多模态输出必须是字典，得到{type(processor_output)}")
            
            # 分析输出结构
            has_image_data = self._detect_image_data(processor_output)
            has_text_data = self._detect_text_data(processor_output)
            
            if not (has_image_data and has_text_data):
                self.logger.warning(
                    f"多模态数据不完整: image={has_image_data}, text={has_text_data}"
                )
            
            # 提取和转换数据
            pixel_values = self._extract_image_data(processor_output)
            text_data = self._extract_text_data(processor_output)
            labels = self._extract_labels(processor_output)
            
            # 确定批大小
            batch_size = self._determine_batch_size(pixel_values, text_data)
            
            # 创建UnifiedBatch
            unified_batch = UnifiedBatch(
                input_ids=text_data.get('input_ids'),
                attention_mask=text_data.get('attention_mask'),
                token_type_ids=text_data.get('token_type_ids'),
                pixel_values=pixel_values,
                labels=labels,
                batch_size=batch_size,
                modality=DataModality.MULTIMODAL.value,
                dataset_name=dataset_name,
                _validation_level=self.validation_level,
                metadata={
                    'adaptation_source': 'multimodal_output',
                    'original_keys': list(processor_output.keys()),
                    'has_image_data': has_image_data,
                    'has_text_data': has_text_data,
                    'has_labels': labels is not None,
                    **kwargs
                }
            )
            
            self.conversion_stats['successful_conversions'] += 1
            return unified_batch
            
        except Exception as e:
            self.conversion_stats['failed_conversions'] += 1
            self.logger.error(f"多模态适配失败: {e}")
            raise ProcessorAdapterError(f"无法适配多模态预处理器输出: {e}") from e
    
    def _detect_image_data(self, output: Dict[str, Any]) -> bool:
        """检测是否包含图像数据"""
        image_keys = ['image', 'pixel_values', 'images', 'vision_output']
        
        for key in image_keys:
            if key in output:
                value = output[key]
                if torch.is_tensor(value) and value.dim() >= 3:
                    return True
                elif isinstance(value, dict) and 'pixel_values' in value:
                    return True
        
        # 检查是否有看起来像图像的张量
        for key, value in output.items():
            if torch.is_tensor(value) and value.dim() >= 3:
                return True
        
        return False
    
    def _detect_text_data(self, output: Dict[str, Any]) -> bool:
        """检测是否包含文本数据"""
        text_keys = ['text', 'text_tokens', 'input_ids', 'text_output']
        
        for key in text_keys:
            if key in output:
                value = output[key]
                if isinstance(value, (str, list)):
                    return True
                elif torch.is_tensor(value) and value.dim() >= 1:
                    return True
                elif isinstance(value, dict) and 'input_ids' in value:
                    return True
        
        return False
    
    def _extract_image_data(self, output: Dict[str, Any]) -> Optional[torch.Tensor]:
        """提取图像数据"""
        # 优先查找标准键名
        for key in ['pixel_values', 'image', 'images']:
            if key in output:
                tensor = output[key]
                if torch.is_tensor(tensor):
                    # 确保是4D张量
                    if tensor.dim() == 3:
                        tensor = tensor.unsqueeze(0)
                    return tensor
        
        # 查找嵌套结构
        if 'vision_output' in output and isinstance(output['vision_output'], dict):
            return self._extract_image_data(output['vision_output'])
        
        # 查找任意看起来像图像的张量
        for key, value in output.items():
            if torch.is_tensor(value) and value.dim() >= 3:
                if value.dim() == 3:
                    value = value.unsqueeze(0)
                return value
        
        return None
    
    def _extract_text_data(self, output: Dict[str, Any]) -> Dict[str, Optional[torch.Tensor]]:
        """提取文本数据"""
        text_data = {
            'input_ids': None,
            'attention_mask': None,
            'token_type_ids': None
        }
        
        # 情况1: 直接包含tokenized字段
        for key in text_data.keys():
            if key in output and torch.is_tensor(output[key]):
                tensor = output[key]
                if tensor.dim() == 1:
                    tensor = tensor.unsqueeze(0)
                text_data[key] = tensor
        
        # 情况2: 嵌套在text_tokens中
        if 'text_tokens' in output and isinstance(output['text_tokens'], dict):
            tokens = output['text_tokens']
            for key in text_data.keys():
                if key in tokens and torch.is_tensor(tokens[key]):
                    tensor = tokens[key]
                    if tensor.dim() == 1:
                        tensor = tensor.unsqueeze(0)
                    text_data[key] = tensor
        
        # 情况3: 嵌套在text_output中
        if 'text_output' in output and isinstance(output['text_output'], dict):
            text_data.update(self._extract_text_data(output['text_output']))
        
        # 情况4: 需要处理原始文本
        if text_data['input_ids'] is None and 'text' in output:
            raw_text = output['text']
            if self.text_adapter and self.text_adapter.has_tokenizer:
                try:
                    temp_batch = self.text_adapter._adapt_raw_text(
                        raw_text, "temp_dataset"
                    )
                    text_data['input_ids'] = temp_batch.input_ids
                    text_data['attention_mask'] = temp_batch.attention_mask
                    text_data['token_type_ids'] = temp_batch.token_type_ids
                except Exception as e:
                    self.logger.warning(f"无法tokenize原始文本: {e}")
        
        return text_data
    
    def _extract_labels(self, output: Dict[str, Any]) -> Optional[torch.Tensor]:
        """提取标签数据"""
        label_keys = ['labels', 'label', 'targets', 'target']
        
        for key in label_keys:
            if key in output:
                labels = output[key]
                if torch.is_tensor(labels):
                    return labels
                else:
                    try:
                        return torch.tensor(labels)
                    except Exception:
                        continue
        
        return None
    
    def _determine_batch_size(self, 
                            pixel_values: Optional[torch.Tensor], 
                            text_data: Dict[str, Optional[torch.Tensor]]) -> int:
        """确定批大小"""
        # 从图像数据推断
        if pixel_values is not None:
            return pixel_values.size(0)
        
        # 从文本数据推断
        if text_data['input_ids'] is not None:
            return text_data['input_ids'].size(0)
        
        # 默认为1
        return 1
    
    def get_supported_output_types(self) -> List[type]:
        """获取支持的输出类型"""
        return [dict]


class ProcessorAdapterFactory:
    """预处理器适配器工厂"""
    
    @staticmethod
    def create_adapter(processor: Any, 
                      validation_level: BatchValidationLevel = BatchValidationLevel.BASIC) -> BaseProcessorAdapter:
        """
        为给定的预处理器创建适配器
        
        Args:
            processor: 预处理器实例
            validation_level: 验证级别
            
        Returns:
            对应的适配器实例
        """
        if isinstance(processor, TextPreprocessor):
            return TextProcessorAdapter(processor, validation_level)
        elif isinstance(processor, ImagePreprocessor):
            return ImageProcessorAdapter(processor, validation_level)
        elif isinstance(processor, MultimodalPreprocessor):
            return MultimodalProcessorAdapter(processor, validation_level)
        else:
            # 尝试通过类名或属性判断
            class_name = processor.__class__.__name__.lower()
            
            if 'text' in class_name:
                return TextProcessorAdapter(processor, validation_level)
            elif 'image' in class_name or 'vision' in class_name:
                return ImageProcessorAdapter(processor, validation_level)
            elif 'multimodal' in class_name:
                return MultimodalProcessorAdapter(processor, validation_level)
            else:
                raise ValueError(f"无法为处理器类型{type(processor)}创建适配器")
    
    @staticmethod
    def adapt_processor_output(processor: Any, 
                             processor_output: Any,
                             dataset_name: str = "unknown",
                             validation_level: BatchValidationLevel = BatchValidationLevel.BASIC,
                             **kwargs) -> UnifiedBatch:
        """
        便捷函数：一步完成预处理器输出的适配
        
        Args:
            processor: 预处理器实例
            processor_output: 预处理器的输出
            dataset_name: 数据集名称
            validation_level: 验证级别
            **kwargs: 额外参数
            
        Returns:
            UnifiedBatch格式的数据
        """
        adapter = ProcessorAdapterFactory.create_adapter(processor, validation_level)
        return adapter.adapt_output(processor_output, dataset_name, **kwargs)


# === 便捷的适配函数 ===
def adapt_text_processor_output(processor: TextPreprocessor,
                               output: Any,
                               dataset_name: str = "text_data",
                               **kwargs) -> UnifiedBatch:
    """便捷函数：适配文本预处理器输出"""
    return ProcessorAdapterFactory.adapt_processor_output(
        processor, output, dataset_name, **kwargs
    )


def adapt_image_processor_output(processor: ImagePreprocessor,
                               output: Any,
                               dataset_name: str = "vision_data",
                               **kwargs) -> UnifiedBatch:
    """便捷函数：适配图像预处理器输出"""
    return ProcessorAdapterFactory.adapt_processor_output(
        processor, output, dataset_name, **kwargs
    )


def adapt_multimodal_processor_output(processor: MultimodalPreprocessor,
                                    output: Any,
                                    dataset_name: str = "multimodal_data",
                                    **kwargs) -> UnifiedBatch:
    """便捷函数：适配多模态预处理器输出"""
    return ProcessorAdapterFactory.adapt_processor_output(
        processor, output, dataset_name, **kwargs
    )