"""
统一批数据格式实现
解决数据流格式断裂和性能问题的核心组件
"""

import torch
import warnings
from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass, field
from enum import Enum
import time
import copy


class DataModality(Enum):
    """数据模态枚举"""
    TEXT = "text"
    VISION = "vision" 
    MULTIMODAL = "multimodal"
    UNKNOWN = "unknown"


class BatchValidationLevel(Enum):
    """批验证级别"""
    NONE = "none"        # 无验证（最高性能）
    BASIC = "basic"      # 基础验证（推荐）
    STRICT = "strict"    # 严格验证（调试用）


@dataclass
class UnifiedBatch:
    """
    统一批数据格式 - 经过深度优化的版本
    
    设计目标：
    1. 零拷贝转换：尽可能复用现有tensor，避免内存开销
    2. 类型安全：强类型检查，减少运行时错误  
    3. 性能优化：避免不必要的验证和转换
    4. 向后兼容：支持现有代码的平滑迁移
    5. 调试友好：丰富的元信息和错误提示
    """
    
    # === 核心数据字段 ===
    input_ids: Optional[torch.Tensor] = None
    attention_mask: Optional[torch.Tensor] = None  
    token_type_ids: Optional[torch.Tensor] = None
    pixel_values: Optional[torch.Tensor] = None
    labels: Optional[torch.Tensor] = None
    
    # === 必需元信息 ===
    batch_size: int
    modality: str  # 使用字符串而非枚举以提高性能
    dataset_name: str
    
    # === 可选元信息 ===
    sequence_length: Optional[int] = None
    device: Optional[torch.device] = None
    
    # === 扩展字段 ===
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # === 内部字段（性能和兼容性）===  
    _legacy_format: Optional[Dict[str, Any]] = None
    _validation_level: BatchValidationLevel = BatchValidationLevel.BASIC
    _performance_stats: Dict[str, float] = field(default_factory=dict)
    _creation_time: float = field(default_factory=time.time)
    
    def __post_init__(self):
        """后初始化：根据验证级别进行检查"""
        if self._validation_level != BatchValidationLevel.NONE:
            self._validate_and_infer()
    
    def _validate_and_infer(self):
        """验证数据并推断缺失信息"""
        # 推断缺失的元信息
        self._infer_missing_metadata()
        
        # 根据验证级别进行检查
        if self._validation_level == BatchValidationLevel.BASIC:
            self._basic_validation()
        elif self._validation_level == BatchValidationLevel.STRICT:
            self._strict_validation()
    
    def _infer_missing_metadata(self):
        """推断缺失的元信息"""
        # 推断序列长度
        if self.sequence_length is None and self.input_ids is not None:
            self.sequence_length = self.input_ids.size(-1)
        
        # 推断设备
        if self.device is None:
            for tensor in [self.input_ids, self.attention_mask, self.pixel_values, self.labels]:
                if tensor is not None:
                    self.device = tensor.device
                    break
    
    def _basic_validation(self):
        """基础验证：只检查关键问题"""
        # 检查批大小一致性（最重要的检查）
        actual_batch_sizes = []
        
        if self.input_ids is not None:
            actual_batch_sizes.append(('input_ids', self.input_ids.size(0)))
        if self.pixel_values is not None:
            actual_batch_sizes.append(('pixel_values', self.pixel_values.size(0)))
        if self.labels is not None:
            actual_batch_sizes.append(('labels', self.labels.size(0)))
        
        for field_name, actual_size in actual_batch_sizes:
            if actual_size != self.batch_size:
                raise ValueError(
                    f"批大小不一致: {field_name}={actual_size}, 期望={self.batch_size}"
                )
    
    def _strict_validation(self):
        """严格验证：全面检查所有潜在问题"""
        self._basic_validation()
        
        # 模态一致性检查
        has_text = self.input_ids is not None
        has_vision = self.pixel_values is not None
        
        if self.modality == DataModality.TEXT.value and not has_text:
            raise ValueError("模态为text但缺少文本数据")
        elif self.modality == DataModality.VISION.value and not has_vision:
            raise ValueError("模态为vision但缺少视觉数据") 
        elif self.modality == DataModality.MULTIMODAL.value and not (has_text and has_vision):
            raise ValueError("模态为multimodal但缺少对应数据")
        
        # 设备一致性检查
        devices = set()
        for tensor in [self.input_ids, self.attention_mask, self.token_type_ids, 
                      self.pixel_values, self.labels]:
            if tensor is not None:
                devices.add(tensor.device)
        
        if len(devices) > 1:
            raise ValueError(f"张量在不同设备上: {devices}")
        
        # 张量维度合理性检查
        if self.input_ids is not None and self.input_ids.dim() != 2:
            warnings.warn(f"input_ids期望2维，实际{self.input_ids.dim()}维")
        
        if self.pixel_values is not None and self.pixel_values.dim() != 4:
            warnings.warn(f"pixel_values期望4维，实际{self.pixel_values.dim()}维")
    
    # === 高性能转换方法 ===
    def to_device(self, device: torch.device, non_blocking: bool = False) -> 'UnifiedBatch':
        """
        高性能设备转移
        
        Args:
            device: 目标设备
            non_blocking: 是否使用非阻塞转移
            
        Returns:
            新的UnifiedBatch实例（原实例不变）
        """
        # 性能优化：如果已在目标设备，直接返回自身
        if self.device == device:
            return self
        
        # 使用浅拷贝创建新实例，只转移张量
        new_batch = copy.copy(self)
        
        # 转移张量（只转移非None的）
        if self.input_ids is not None:
            new_batch.input_ids = self.input_ids.to(device, non_blocking=non_blocking)
        if self.attention_mask is not None:
            new_batch.attention_mask = self.attention_mask.to(device, non_blocking=non_blocking)
        if self.token_type_ids is not None:
            new_batch.token_type_ids = self.token_type_ids.to(device, non_blocking=non_blocking)
        if self.pixel_values is not None:
            new_batch.pixel_values = self.pixel_values.to(device, non_blocking=non_blocking)
        if self.labels is not None:
            new_batch.labels = self.labels.to(device, non_blocking=non_blocking)
        
        # 更新设备信息
        new_batch.device = device
        
        # 更新性能统计（浅拷贝metadata以避免影响原实例）
        new_batch._performance_stats = self._performance_stats.copy()
        new_batch._performance_stats['device_transfers'] = \
            self._performance_stats.get('device_transfers', 0) + 1
        
        return new_batch
    
    def get_model_inputs(self, model_type: str = "auto") -> Dict[str, torch.Tensor]:
        """
        获取特定模型类型的输入
        
        Args:
            model_type: 模型类型 ("text", "vision", "multimodal", "auto")
            
        Returns:
            模型输入字典
        """
        if model_type == "auto":
            model_type = self.modality
        
        inputs = {}
        
        if model_type in ["text", "multimodal"]:
            if self.input_ids is not None:
                inputs['input_ids'] = self.input_ids
            if self.attention_mask is not None:
                inputs['attention_mask'] = self.attention_mask
            if self.token_type_ids is not None:
                inputs['token_type_ids'] = self.token_type_ids
        
        if model_type in ["vision", "multimodal"]:
            if self.pixel_values is not None:
                inputs['pixel_values'] = self.pixel_values
        
        if not inputs:
            raise ValueError(f"无法为模型类型'{model_type}'生成输入：缺少对应数据")
        
        return inputs
    
    # === 向后兼容性方法 ===
    @classmethod
    def from_legacy_batch(cls, 
                         legacy_batch: Union[Dict[str, Any], 'UnifiedBatch'], 
                         modality: str,
                         dataset_name: str,
                         validation_level: BatchValidationLevel = BatchValidationLevel.BASIC) -> 'UnifiedBatch':
        """
        从旧格式创建UnifiedBatch
        
        这是关键的向后兼容方法，处理现有的所有数据格式
        """
        # 快速路径：如果已经是UnifiedBatch
        if isinstance(legacy_batch, cls):
            return legacy_batch
        
        # 确保输入是字典
        if not isinstance(legacy_batch, dict):
            raise TypeError(f"期望dict类型，得到{type(legacy_batch)}")
        
        # 初始化字段
        batch_data = {
            'modality': modality,
            'dataset_name': dataset_name,
            '_validation_level': validation_level,
            '_legacy_format': legacy_batch.copy()  # 保留原始格式
        }
        
        # 处理不同格式的legacy数据
        try:
            # Format 1: 标准tokenized格式
            if 'input_ids' in legacy_batch:
                batch_data.update({
                    'input_ids': legacy_batch['input_ids'],
                    'attention_mask': legacy_batch.get('attention_mask'),
                    'token_type_ids': legacy_batch.get('token_type_ids'),
                    'labels': legacy_batch.get('labels'),
                    'batch_size': legacy_batch['input_ids'].size(0)
                })
            
            # Format 2: 视觉数据格式  
            elif 'pixel_values' in legacy_batch:
                batch_data.update({
                    'pixel_values': legacy_batch['pixel_values'],
                    'labels': legacy_batch.get('labels'),
                    'batch_size': legacy_batch['pixel_values'].size(0)
                })
            
            # Format 3: 原始文本格式（需要预处理）
            elif 'text' in legacy_batch:
                # 这种情况通常需要外部tokenization
                # 暂时创建一个占位UnifiedBatch，由上层预处理器完成tokenization
                texts = legacy_batch['text']
                batch_size = len(texts) if isinstance(texts, (list, tuple)) else 1
                batch_data.update({
                    'batch_size': batch_size,
                    'metadata': {'raw_text': texts, 'needs_tokenization': True}
                })
            
            # Format 4: 其他格式 - 尝试自动检测
            else:
                # 尝试从任意tensor推断信息
                tensor_info = []
                for key, value in legacy_batch.items():
                    if torch.is_tensor(value) and value.numel() > 0:
                        tensor_info.append((key, value))
                
                if tensor_info:
                    # 使用第一个非空tensor的batch维度
                    first_tensor_name, first_tensor = tensor_info[0]
                    batch_data['batch_size'] = first_tensor.size(0) if first_tensor.dim() > 0 else 1
                    
                    # 如果有标准字段名，直接映射
                    for key, value in legacy_batch.items():
                        if key in ['input_ids', 'attention_mask', 'token_type_ids', 
                                  'pixel_values', 'labels'] and torch.is_tensor(value):
                            batch_data[key] = value
                else:
                    # 完全无法识别的格式
                    batch_data['batch_size'] = 1
                    batch_data['metadata'] = {'unknown_format': True, 'original_keys': list(legacy_batch.keys())}
            
            return cls(**batch_data)
            
        except Exception as e:
            # 创建失败时的错误处理
            error_msg = (f"无法从legacy格式创建UnifiedBatch: {e}\n"
                        f"Legacy batch keys: {list(legacy_batch.keys())}\n" 
                        f"Modality: {modality}, Dataset: {dataset_name}")
            raise ValueError(error_msg) from e
    
    def to_legacy_format(self) -> Dict[str, torch.Tensor]:
        """转换为旧格式（向后兼容）"""
        # 如果有保存的legacy格式，直接返回
        if self._legacy_format is not None:
            return self._legacy_format.copy()
        
        # 否则从当前数据重建
        legacy = {}
        
        # 只添加非None的张量字段
        tensor_fields = ['input_ids', 'attention_mask', 'token_type_ids', 
                        'pixel_values', 'labels']
        
        for field in tensor_fields:
            value = getattr(self, field)
            if value is not None:
                legacy[field] = value
        
        return legacy
    
    # === 性能和调试方法 ===
    def get_memory_usage(self) -> Dict[str, Any]:
        """获取详细的内存使用统计"""
        usage = {'tensors': {}, 'total_bytes': 0, 'total_elements': 0}
        
        tensor_fields = ['input_ids', 'attention_mask', 'token_type_ids', 
                        'pixel_values', 'labels']
        
        for field_name in tensor_fields:
            tensor = getattr(self, field_name)
            if tensor is not None:
                elements = tensor.nelement()
                bytes_per_element = tensor.element_size()
                total_bytes = elements * bytes_per_element
                
                usage['tensors'][field_name] = {
                    'shape': tuple(tensor.shape),
                    'dtype': str(tensor.dtype),
                    'elements': elements,
                    'bytes': total_bytes,
                    'device': str(tensor.device)
                }
                
                usage['total_bytes'] += total_bytes
                usage['total_elements'] += elements
        
        # 转换为人类可读格式
        usage['total_mb'] = usage['total_bytes'] / (1024 * 1024)
        
        return usage
    
    def validate_for_training(self) -> List[str]:
        """验证是否适合训练使用"""
        issues = []
        
        # 检查是否有标签
        if self.labels is None:
            issues.append("缺少labels字段，无法进行监督学习")
        
        # 检查模态数据完整性
        if self.modality == DataModality.TEXT.value:
            if self.input_ids is None:
                issues.append("文本模态缺少input_ids")
            elif self.input_ids.numel() == 0:
                issues.append("input_ids为空张量")
        
        elif self.modality == DataModality.VISION.value:
            if self.pixel_values is None:
                issues.append("视觉模态缺少pixel_values")
            elif self.pixel_values.numel() == 0:
                issues.append("pixel_values为空张量")
        
        elif self.modality == DataModality.MULTIMODAL.value:
            if self.input_ids is None:
                issues.append("多模态缺少文本数据(input_ids)")
            if self.pixel_values is None:
                issues.append("多模态缺少视觉数据(pixel_values)")
        
        # 检查数据合理性
        if self.batch_size <= 0:
            issues.append(f"批大小无效: {self.batch_size}")
        
        # 检查序列长度合理性
        if self.sequence_length is not None and self.sequence_length <= 0:
            issues.append(f"序列长度无效: {self.sequence_length}")
        
        return issues
    
    def get_performance_report(self) -> Dict[str, Any]:
        """获取性能分析报告"""
        current_time = time.time()
        age = current_time - self._creation_time
        
        report = {
            'age_seconds': age,
            'device_transfers': self._performance_stats.get('device_transfers', 0),
            'memory_usage': self.get_memory_usage(),
            'validation_level': self._validation_level.value,
            'has_legacy_format': self._legacy_format is not None
        }
        
        # 添加效率评分
        efficiency_score = 100
        if self._performance_stats.get('device_transfers', 0) > 3:
            efficiency_score -= 20  # 频繁的设备转移降低效率
        if age > 300:  # 5分钟
            efficiency_score -= 10  # 长期存活的batch可能有内存泄露风险
        if self._legacy_format is not None:
            efficiency_score -= 5   # 保留legacy格式增加内存开销
        
        report['efficiency_score'] = max(0, efficiency_score)
        
        return report
    
    def __repr__(self) -> str:
        """调试友好的字符串表示"""
        parts = [
            f"modality={self.modality}",
            f"batch_size={self.batch_size}",
            f"dataset={self.dataset_name}"
        ]
        
        # 添加张量形状信息
        if self.input_ids is not None:
            parts.append(f"text_shape={tuple(self.input_ids.shape)}")
        
        if self.pixel_values is not None:
            parts.append(f"vision_shape={tuple(self.pixel_values.shape)}")
        
        if self.labels is not None:
            parts.append(f"labels_shape={tuple(self.labels.shape)}")
        
        if self.device is not None:
            parts.append(f"device={self.device}")
        
        # 添加性能信息（如果有）
        transfers = self._performance_stats.get('device_transfers', 0)
        if transfers > 0:
            parts.append(f"transfers={transfers}")
        
        return f"UnifiedBatch({', '.join(parts)})"
    
    def __len__(self) -> int:
        """返回批大小"""
        return self.batch_size
    
    def __getitem__(self, idx: int) -> 'UnifiedBatch':
        """获取单个样本（返回batch_size=1的UnifiedBatch）"""
        if not (0 <= idx < self.batch_size):
            raise IndexError(f"索引{idx}超出批大小{self.batch_size}")
        
        # 创建单样本batch
        sample_data = {
            'batch_size': 1,
            'modality': self.modality,
            'dataset_name': self.dataset_name,
            'device': self.device,
            '_validation_level': BatchValidationLevel.NONE  # 单样本不需要验证
        }
        
        # 提取对应索引的张量切片
        if self.input_ids is not None:
            sample_data['input_ids'] = self.input_ids[idx:idx+1]
        if self.attention_mask is not None:
            sample_data['attention_mask'] = self.attention_mask[idx:idx+1]
        if self.token_type_ids is not None:
            sample_data['token_type_ids'] = self.token_type_ids[idx:idx+1]
        if self.pixel_values is not None:
            sample_data['pixel_values'] = self.pixel_values[idx:idx+1]
        if self.labels is not None:
            sample_data['labels'] = self.labels[idx:idx+1]
        
        # 复制相关metadata
        if self.sequence_length is not None:
            sample_data['sequence_length'] = self.sequence_length
        
        sample_data['metadata'] = self.metadata.copy()
        sample_data['metadata']['extracted_from_batch'] = True
        sample_data['metadata']['original_batch_size'] = self.batch_size
        sample_data['metadata']['sample_index'] = idx
        
        return UnifiedBatch(**sample_data)


# === 便捷函数 ===
def create_text_batch(input_ids: torch.Tensor,
                     attention_mask: Optional[torch.Tensor] = None,
                     labels: Optional[torch.Tensor] = None,
                     dataset_name: str = "text_data") -> UnifiedBatch:
    """便捷函数：创建文本批数据"""
    return UnifiedBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        batch_size=input_ids.size(0),
        modality=DataModality.TEXT.value,
        dataset_name=dataset_name
    )


def create_vision_batch(pixel_values: torch.Tensor,
                       labels: Optional[torch.Tensor] = None,
                       dataset_name: str = "vision_data") -> UnifiedBatch:
    """便捷函数：创建视觉批数据"""
    return UnifiedBatch(
        pixel_values=pixel_values,
        labels=labels,
        batch_size=pixel_values.size(0),
        modality=DataModality.VISION.value,
        dataset_name=dataset_name
    )


def create_multimodal_batch(input_ids: torch.Tensor,
                           pixel_values: torch.Tensor,
                           attention_mask: Optional[torch.Tensor] = None,
                           labels: Optional[torch.Tensor] = None,
                           dataset_name: str = "multimodal_data") -> UnifiedBatch:
    """便捷函数：创建多模态批数据"""
    return UnifiedBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        labels=labels,
        batch_size=input_ids.size(0),
        modality=DataModality.MULTIMODAL.value,
        dataset_name=dataset_name
    )


def batch_collate_fn(batch_list: List[UnifiedBatch]) -> UnifiedBatch:
    """
    UnifiedBatch的collate函数
    用于DataLoader的collate_fn参数
    """
    if not batch_list:
        raise ValueError("批列表为空")
    
    # 检查兼容性
    first_batch = batch_list[0]
    modality = first_batch.modality
    
    for i, batch in enumerate(batch_list[1:], 1):
        if batch.modality != modality:
            raise ValueError(f"批{i}的模态({batch.modality})与第一批({modality})不匹配")
    
    # 合并张量
    combined_data = {
        'modality': modality,
        'dataset_name': f"combined_{len(batch_list)}_batches",
        'batch_size': sum(b.batch_size for b in batch_list),
        '_validation_level': BatchValidationLevel.BASIC
    }
    
    # 合并各个张量字段
    tensor_fields = ['input_ids', 'attention_mask', 'token_type_ids', 'pixel_values', 'labels']
    
    for field in tensor_fields:
        tensors = [getattr(batch, field) for batch in batch_list if getattr(batch, field) is not None]
        if tensors:
            try:
                combined_data[field] = torch.cat(tensors, dim=0)
            except RuntimeError as e:
                # 处理形状不匹配的情况
                warnings.warn(f"合并{field}时出错: {e}，跳过该字段")
    
    # 合并metadata
    combined_metadata = {}
    for i, batch in enumerate(batch_list):
        combined_metadata[f'batch_{i}'] = batch.metadata
    
    combined_data['metadata'] = combined_metadata
    
    return UnifiedBatch(**combined_data)