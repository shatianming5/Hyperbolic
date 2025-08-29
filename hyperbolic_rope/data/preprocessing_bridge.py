"""
预处理格式桥接器
解决现有预处理器输出与StandardBatch格式不匹配的问题：
- 字段名映射和格式转换
- 缺失字段补全
- 批处理格式标准化
- 向后兼容性保证
"""

import torch
import warnings
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass
from PIL import Image

from .data_adapter import StandardBatch, DataModality
from .preprocessing import TextPreprocessor, ImagePreprocessor, MultimodalPreprocessor


class PreprocessingFormatError(Exception):
    """预处理格式错误"""
    pass


@dataclass
class FieldMapping:
    """字段映射配置"""
    image_field: str = "image"              # 图像字段名 -> pixel_values
    text_tokens_field: str = "text_tokens"  # 文本token字段名 -> input_ids等
    text_field: str = "text"               # 原始文本字段
    input_ids_key: str = "input_ids"       # token字典中的input_ids键
    attention_mask_key: str = "attention_mask"  # token字典中的attention_mask键


class PreprocessingBridge:
    """
    预处理格式桥接器
    
    将现有预处理器的输出转换为StandardBatch格式
    """
    
    def __init__(self, field_mapping: Optional[FieldMapping] = None):
        self.field_mapping = field_mapping or FieldMapping()
    
    def convert_text_output(self, text_output: Dict[str, Any]) -> Dict[str, Any]:
        """
        转换文本预处理器输出到StandardBatch格式
        
        Args:
            text_output: TextPreprocessor.tokenize()的输出
            
        Returns:
            StandardBatch兼容的字典
        """
        try:
            batch = {}
            
            # 直接映射标准transformer字段
            if 'input_ids' in text_output:
                batch['input_ids'] = text_output['input_ids']
            if 'attention_mask' in text_output:
                batch['attention_mask'] = text_output['attention_mask']
            if 'token_type_ids' in text_output:
                batch['token_type_ids'] = text_output['token_type_ids']
            
            # 添加元数据
            if 'input_ids' in batch:
                tensor = batch['input_ids']
                if tensor.dim() == 2:  # (batch_size, seq_len)
                    batch['batch_size'] = tensor.size(0)
                elif tensor.dim() == 1:  # (seq_len,) - 单样本
                    batch['batch_size'] = 1
                    # 添加batch维度
                    for key in ['input_ids', 'attention_mask', 'token_type_ids']:
                        if key in batch:
                            batch[key] = batch[key].unsqueeze(0)
                else:
                    warnings.warn(f"意外的input_ids维度: {tensor.dim()}")
                    batch['batch_size'] = 1
            
            batch['modality'] = DataModality.TEXT.value
            
            return batch
            
        except Exception as e:
            raise PreprocessingFormatError(f"文本输出转换失败: {e}")
    
    def convert_multimodal_output(self, multimodal_output: Dict[str, Any]) -> Dict[str, Any]:
        """
        转换多模态预处理器输出到StandardBatch格式
        
        Args:
            multimodal_output: MultimodalPreprocessor输出
            
        Returns:
            StandardBatch兼容的字典
        """
        try:
            batch = {}
            
            # 1. 处理图像字段
            image_field = self.field_mapping.image_field
            if image_field in multimodal_output:
                image_tensor = multimodal_output[image_field]
                if isinstance(image_tensor, torch.Tensor):
                    # 确保有正确的维度 (C, H, W) -> (1, C, H, W)
                    if image_tensor.dim() == 3:
                        image_tensor = image_tensor.unsqueeze(0)
                    batch['pixel_values'] = image_tensor
                else:
                    warnings.warn(f"图像字段{image_field}不是tensor类型: {type(image_tensor)}")
            
            # 2. 处理文本tokens字段
            text_tokens_field = self.field_mapping.text_tokens_field
            if text_tokens_field in multimodal_output:
                text_tokens = multimodal_output[text_tokens_field]
                if isinstance(text_tokens, dict):
                    # 提取标准transformer字段
                    input_ids_key = self.field_mapping.input_ids_key
                    attention_mask_key = self.field_mapping.attention_mask_key
                    
                    if input_ids_key in text_tokens:
                        input_ids = text_tokens[input_ids_key]
                        if isinstance(input_ids, torch.Tensor):
                            if input_ids.dim() == 1:
                                input_ids = input_ids.unsqueeze(0)
                            batch['input_ids'] = input_ids
                    
                    if attention_mask_key in text_tokens:
                        attention_mask = text_tokens[attention_mask_key]
                        if isinstance(attention_mask, torch.Tensor):
                            if attention_mask.dim() == 1:
                                attention_mask = attention_mask.unsqueeze(0)
                            batch['attention_mask'] = attention_mask
                    
                    # 处理其他可能的字段
                    if 'token_type_ids' in text_tokens:
                        token_type_ids = text_tokens['token_type_ids']
                        if isinstance(token_type_ids, torch.Tensor):
                            if token_type_ids.dim() == 1:
                                token_type_ids = token_type_ids.unsqueeze(0)
                            batch['token_type_ids'] = token_type_ids
                else:
                    warnings.warn(f"文本tokens字段{text_tokens_field}不是字典类型: {type(text_tokens)}")
            
            # 3. 推断batch_size
            batch_size = 1  # 默认
            if 'input_ids' in batch:
                batch_size = batch['input_ids'].size(0)
            elif 'pixel_values' in batch:
                batch_size = batch['pixel_values'].size(0)
            batch['batch_size'] = batch_size
            
            # 4. 设置模态
            batch['modality'] = DataModality.MULTIMODAL.value
            
            # 5. 保存原始数据到metadata
            metadata = {}
            text_field = self.field_mapping.text_field
            if text_field in multimodal_output:
                metadata['original_text'] = multimodal_output[text_field]
            if 'image_stats' in multimodal_output:
                metadata['image_stats'] = multimodal_output['image_stats']
            if 'text_stats' in multimodal_output:
                metadata['text_stats'] = multimodal_output['text_stats']
            
            if metadata:
                batch['metadata'] = metadata
            
            return batch
            
        except Exception as e:
            raise PreprocessingFormatError(f"多模态输出转换失败: {e}")
    
    def convert_batch_list(self, outputs: List[Dict[str, Any]], 
                          output_type: str = "multimodal") -> Dict[str, Any]:
        """
        将多个预处理器输出合并为批处理格式
        
        Args:
            outputs: 预处理器输出列表
            output_type: 输出类型 ("text", "multimodal")
            
        Returns:
            批处理格式的StandardBatch
        """
        if not outputs:
            raise PreprocessingFormatError("输出列表为空")
        
        try:
            # 转换每个输出
            converted_outputs = []
            for output in outputs:
                if output_type == "text":
                    converted = self.convert_text_output(output)
                elif output_type == "multimodal":
                    converted = self.convert_multimodal_output(output)
                else:
                    raise ValueError(f"不支持的输出类型: {output_type}")
                converted_outputs.append(converted)
            
            # 合并为批处理
            batch = self._merge_batch_outputs(converted_outputs)
            return batch
            
        except Exception as e:
            raise PreprocessingFormatError(f"批处理转换失败: {e}")
    
    def _merge_batch_outputs(self, batch_outputs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """将多个单样本输出合并为批处理输出"""
        if not batch_outputs:
            return {}
        
        merged = {}
        first_batch = batch_outputs[0]
        
        # 合并tensor字段
        tensor_fields = ['input_ids', 'attention_mask', 'token_type_ids', 'pixel_values']
        for field in tensor_fields:
            if field in first_batch:
                tensors = []
                for batch in batch_outputs:
                    if field in batch and isinstance(batch[field], torch.Tensor):
                        tensor = batch[field]
                        # 确保有batch维度
                        if tensor.dim() == 1 and field in ['input_ids', 'attention_mask', 'token_type_ids']:
                            tensor = tensor.unsqueeze(0)
                        elif tensor.dim() == 3 and field == 'pixel_values':
                            tensor = tensor.unsqueeze(0)
                        tensors.append(tensor)
                
                if tensors:
                    try:
                        merged[field] = torch.cat(tensors, dim=0)
                    except Exception as e:
                        warnings.warn(f"合并{field}字段失败: {e}")
        
        # 合并元数据
        merged['batch_size'] = len(batch_outputs)
        merged['modality'] = first_batch.get('modality', DataModality.MULTIMODAL.value)
        
        # 合并metadata
        if any('metadata' in batch for batch in batch_outputs):
            merged_metadata = {}
            for i, batch in enumerate(batch_outputs):
                if 'metadata' in batch:
                    merged_metadata[f'sample_{i}'] = batch['metadata']
            merged['metadata'] = merged_metadata
        
        return merged


def create_preprocessing_bridge_for_existing_code():
    """
    为现有代码创建预处理桥接器
    提供即插即用的格式转换功能
    """
    return PreprocessingBridge()


# 便捷函数
def bridge_text_preprocessing(text_output: Dict[str, Any]) -> Dict[str, Any]:
    """桥接文本预处理输出"""
    bridge = PreprocessingBridge()
    return bridge.convert_text_output(text_output)


def bridge_multimodal_preprocessing(multimodal_output: Dict[str, Any]) -> Dict[str, Any]:
    """桥接多模态预处理输出"""
    bridge = PreprocessingBridge()
    return bridge.convert_multimodal_output(multimodal_output)