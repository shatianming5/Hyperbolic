"""
统一数据工厂
提供UnifiedBatch格式的数据流，同时保持向后兼容
解决DataFactory返回Dict[str, DataLoader]与训练器期望单一数据流不匹配的问题
"""

import torch
from torch.utils.data import DataLoader, Dataset
from typing import Dict, Any, List, Optional, Union, Iterator, Callable
import logging
import warnings
from pathlib import Path
from enum import Enum

from .unified_batch import UnifiedBatch, DataModality, BatchValidationLevel
from .processor_adapters import ProcessorAdapterFactory, BaseProcessorAdapter
from .data_factory import DataFactory  # 原有的DataFactory
from .preprocessing import TextPreprocessor, ImagePreprocessor, MultimodalPreprocessor


class DataFlowMode(Enum):
    """数据流模式"""
    UNIFIED_SINGLE = "unified_single"        # 统一的单一数据流
    UNIFIED_MULTIPLE = "unified_multiple"    # 统一格式的多数据流
    LEGACY_COMPATIBLE = "legacy_compatible"  # 向后兼容模式
    ADAPTIVE = "adaptive"                    # 自适应模式


class BatchMergeStrategy(Enum):
    """批合并策略"""
    ROUND_ROBIN = "round_robin"      # 轮流取样
    WEIGHTED = "weighted"            # 按权重取样  
    SEQUENTIAL = "sequential"        # 顺序处理
    RANDOM = "random"               # 随机取样
    SIZE_BALANCED = "size_balanced"  # 按数据集大小平衡


class UnifiedDataFactory:
    """
    统一数据工厂 - 提供UnifiedBatch格式的数据流
    
    设计目标：
    1. 解决接口不匹配：提供单一统一数据流
    2. 保持向后兼容：支持原有DataFactory接口
    3. 格式标准化：所有输出都是UnifiedBatch格式
    4. 性能优化：减少转换开销
    5. 灵活配置：支持多种数据流模式
    """
    
    def __init__(self, 
                 config: Dict[str, Any],
                 legacy_data_factory: Optional[DataFactory] = None,
                 default_validation_level: BatchValidationLevel = BatchValidationLevel.BASIC):
        self.config = config
        self.default_validation_level = default_validation_level
        self.logger = logging.getLogger(__name__)
        
        # 初始化或重用原有DataFactory
        if legacy_data_factory is not None:
            self.legacy_factory = legacy_data_factory
        else:
            self.legacy_factory = DataFactory(config)
        
        # 创建预处理器适配器
        self._setup_processor_adapters()
        
        # 数据流缓存
        self._dataloader_cache = {}
        self._unified_iterator_cache = {}
        
        # 统计信息
        self.stats = {
            'unified_batches_created': 0,
            'legacy_adaptations': 0,
            'cache_hits': 0,
            'cache_misses': 0
        }
        
        self.logger.info("UnifiedDataFactory初始化完成")
    
    def _setup_processor_adapters(self):
        """设置预处理器适配器"""
        self.processor_adapters = {}
        
        # 文本预处理器适配器
        if hasattr(self.legacy_factory, 'text_processor') and self.legacy_factory.text_processor:
            self.processor_adapters['text'] = ProcessorAdapterFactory.create_adapter(
                self.legacy_factory.text_processor, self.default_validation_level
            )
        
        # 图像预处理器适配器
        if hasattr(self.legacy_factory, 'image_processor') and self.legacy_factory.image_processor:
            self.processor_adapters['image'] = ProcessorAdapterFactory.create_adapter(
                self.legacy_factory.image_processor, self.default_validation_level
            )
        
        # 多模态预处理器适配器
        if hasattr(self.legacy_factory, 'multimodal_processor') and self.legacy_factory.multimodal_processor:
            self.processor_adapters['multimodal'] = ProcessorAdapterFactory.create_adapter(
                self.legacy_factory.multimodal_processor, self.default_validation_level
            )
    
    # === 主要接口方法 ===
    
    def create_unified_dataloader(self,
                                 dataset_type: str,
                                 dataset_name: str = "default",
                                 split: str = "train",
                                 batch_size: Optional[int] = None,
                                 merge_strategy: BatchMergeStrategy = BatchMergeStrategy.ROUND_ROBIN,
                                 **kwargs) -> Iterator[UnifiedBatch]:
        """
        创建统一格式的数据迭代器
        
        这是解决接口不匹配问题的核心方法：
        - 输入：数据集类型和配置
        - 输出：UnifiedBatch格式的迭代器
        
        Args:
            dataset_type: 数据集类型 ("text", "vision", "multimodal")
            dataset_name: 数据集名称
            split: 数据分割 ("train", "val", "test")
            batch_size: 批大小（如果为None，使用配置中的值）
            merge_strategy: 多数据集合并策略
            **kwargs: 额外参数
            
        Returns:
            UnifiedBatch格式的数据迭代器
        """
        # 生成缓存键
        cache_key = self._generate_cache_key(
            dataset_type, dataset_name, split, batch_size, merge_strategy, **kwargs
        )
        
        # 检查缓存
        if cache_key in self._unified_iterator_cache:
            self.stats['cache_hits'] += 1
            self.logger.debug(f"使用缓存的统一数据迭代器: {cache_key}")
            return self._unified_iterator_cache[cache_key]
        
        self.stats['cache_misses'] += 1
        
        try:
            # 使用原有DataFactory创建数据加载器
            dataset_configs = self._create_dataset_configs(dataset_type, dataset_name, **kwargs)
            legacy_dataloaders = self.legacy_factory.create_dataloader_for_experiment(
                experiment_type=self.config.get('experiment_type', 'basic'),
                dataset_configs=dataset_configs,
                split=split
            )
            
            # 转换为统一迭代器
            if len(legacy_dataloaders) == 1:
                # 单一数据集
                dataloader = next(iter(legacy_dataloaders.values()))
                dataset_name = next(iter(legacy_dataloaders.keys()))
                unified_iterator = self._create_single_dataset_iterator(
                    dataloader, dataset_type, dataset_name
                )
            else:
                # 多数据集，需要合并
                unified_iterator = self._create_merged_dataset_iterator(
                    legacy_dataloaders, dataset_type, merge_strategy
                )
            
            # 缓存结果
            self._unified_iterator_cache[cache_key] = unified_iterator
            
            self.logger.info(
                f"创建统一数据迭代器成功: {dataset_type}/{dataset_name}/{split}"
            )
            
            return unified_iterator
            
        except Exception as e:
            self.logger.error(f"创建统一数据迭代器失败: {e}")
            raise RuntimeError(f"无法创建统一数据迭代器: {e}") from e
    
    def create_for_experiment(self,
                             experiment_type: str,
                             dataset_configs: List[Dict[str, Any]],
                             split: str = "train",
                             flow_mode: DataFlowMode = DataFlowMode.ADAPTIVE,
                             merge_strategy: BatchMergeStrategy = BatchMergeStrategy.ROUND_ROBIN,
                             **kwargs) -> Union[Iterator[UnifiedBatch], Dict[str, Iterator[UnifiedBatch]]]:
        """
        为实验创建数据流
        
        根据flow_mode返回不同格式：
        - UNIFIED_SINGLE: 单一合并的数据流
        - UNIFIED_MULTIPLE: 多个独立的统一数据流  
        - LEGACY_COMPATIBLE: 保持原有接口格式
        - ADAPTIVE: 根据配置自动选择
        
        Args:
            experiment_type: 实验类型
            dataset_configs: 数据集配置列表
            split: 数据分割
            flow_mode: 数据流模式
            merge_strategy: 合并策略
            **kwargs: 额外参数
            
        Returns:
            根据flow_mode返回单一迭代器或迭代器字典
        """
        # 自适应模式：根据数据集数量和实验类型选择模式
        if flow_mode == DataFlowMode.ADAPTIVE:
            flow_mode = self._determine_optimal_flow_mode(
                experiment_type, dataset_configs, **kwargs
            )
            self.logger.info(f"自适应选择数据流模式: {flow_mode.value}")
        
        try:
            if flow_mode == DataFlowMode.UNIFIED_SINGLE:
                return self._create_unified_single_flow(
                    experiment_type, dataset_configs, split, merge_strategy, **kwargs
                )
            
            elif flow_mode == DataFlowMode.UNIFIED_MULTIPLE:
                return self._create_unified_multiple_flow(
                    experiment_type, dataset_configs, split, **kwargs
                )
            
            elif flow_mode == DataFlowMode.LEGACY_COMPATIBLE:
                return self._create_legacy_compatible_flow(
                    experiment_type, dataset_configs, split, **kwargs
                )
            
            else:
                raise ValueError(f"不支持的数据流模式: {flow_mode}")
                
        except Exception as e:
            self.logger.error(f"创建实验数据流失败: {e}")
            raise
    
    # === 内部实现方法 ===
    
    def _create_single_dataset_iterator(self,
                                       dataloader: DataLoader,
                                       dataset_type: str,
                                       dataset_name: str) -> Iterator[UnifiedBatch]:
        """创建单数据集的统一迭代器"""
        
        def unified_iterator():
            for batch in dataloader:
                try:
                    # 尝试使用适配器转换
                    if dataset_type in self.processor_adapters:
                        adapter = self.processor_adapters[dataset_type]
                        unified_batch = adapter.adapt_output(
                            batch, dataset_name, source="dataloader"
                        )
                    else:
                        # 直接使用UnifiedBatch的from_legacy_batch方法
                        modality = self._infer_modality(dataset_type)
                        unified_batch = UnifiedBatch.from_legacy_batch(
                            batch, modality, dataset_name, self.default_validation_level
                        )
                    
                    # 更新统计
                    self.stats['unified_batches_created'] += 1
                    
                    yield unified_batch
                    
                except Exception as e:
                    self.logger.error(f"批数据转换失败: {e}")
                    # 尝试使用fallback策略
                    try:
                        unified_batch = self._fallback_batch_conversion(
                            batch, dataset_type, dataset_name
                        )
                        self.stats['legacy_adaptations'] += 1
                        yield unified_batch
                    except Exception as fallback_error:
                        self.logger.error(f"Fallback转换也失败: {fallback_error}")
                        raise RuntimeError(
                            f"无法转换批数据: 原始错误={e}, Fallback错误={fallback_error}"
                        ) from e
        
        return unified_iterator()
    
    def _create_merged_dataset_iterator(self,
                                      dataloaders: Dict[str, DataLoader],
                                      dataset_type: str,
                                      merge_strategy: BatchMergeStrategy) -> Iterator[UnifiedBatch]:
        """创建合并多数据集的统一迭代器"""
        
        if merge_strategy == BatchMergeStrategy.ROUND_ROBIN:
            return self._round_robin_merge(dataloaders, dataset_type)
        elif merge_strategy == BatchMergeStrategy.WEIGHTED:
            return self._weighted_merge(dataloaders, dataset_type)
        elif merge_strategy == BatchMergeStrategy.SEQUENTIAL:
            return self._sequential_merge(dataloaders, dataset_type)
        elif merge_strategy == BatchMergeStrategy.RANDOM:
            return self._random_merge(dataloaders, dataset_type)
        elif merge_strategy == BatchMergeStrategy.SIZE_BALANCED:
            return self._size_balanced_merge(dataloaders, dataset_type)
        else:
            raise ValueError(f"不支持的合并策略: {merge_strategy}")
    
    def _round_robin_merge(self,
                          dataloaders: Dict[str, DataLoader],
                          dataset_type: str) -> Iterator[UnifiedBatch]:
        """轮流合并策略"""
        
        # 创建每个数据集的迭代器
        iterators = {}
        for name, dataloader in dataloaders.items():
            iterators[name] = self._create_single_dataset_iterator(
                dataloader, dataset_type, name
            )
        
        def round_robin_iterator():
            active_iterators = list(iterators.items())
            
            while active_iterators:
                finished_iterators = []
                
                for i, (name, iterator) in enumerate(active_iterators):
                    try:
                        batch = next(iterator)
                        # 添加轮流信息到metadata
                        batch.metadata.update({
                            'merge_strategy': 'round_robin',
                            'source_dataset': name,
                            'round_position': i
                        })
                        yield batch
                    except StopIteration:
                        finished_iterators.append(i)
                
                # 移除已完成的迭代器
                for i in reversed(finished_iterators):
                    active_iterators.pop(i)
        
        return round_robin_iterator()
    
    def _weighted_merge(self,
                       dataloaders: Dict[str, DataLoader],
                       dataset_type: str) -> Iterator[UnifiedBatch]:
        """按权重合并策略"""
        import random
        
        # 计算每个数据集的权重（基于大小）
        weights = {}
        total_size = 0
        
        for name, dataloader in dataloaders.items():
            size = len(dataloader) if hasattr(dataloader, '__len__') else 1000
            weights[name] = size
            total_size += size
        
        # 标准化权重
        for name in weights:
            weights[name] = weights[name] / total_size
        
        # 创建迭代器
        iterators = {}
        for name, dataloader in dataloaders.items():
            iterators[name] = self._create_single_dataset_iterator(
                dataloader, dataset_type, name
            )
        
        def weighted_iterator():
            active_iterators = list(iterators.items())
            
            while active_iterators:
                # 按权重选择数据集
                dataset_names = [name for name, _ in active_iterators]
                dataset_weights = [weights[name] for name in dataset_names]
                
                selected_name = random.choices(dataset_names, weights=dataset_weights)[0]
                
                # 找到对应的迭代器
                for i, (name, iterator) in enumerate(active_iterators):
                    if name == selected_name:
                        try:
                            batch = next(iterator)
                            batch.metadata.update({
                                'merge_strategy': 'weighted',
                                'source_dataset': name,
                                'dataset_weight': weights[name]
                            })
                            yield batch
                            break
                        except StopIteration:
                            active_iterators.pop(i)
                            if name in weights:
                                del weights[name]
                            break
        
        return weighted_iterator()
    
    def _sequential_merge(self,
                         dataloaders: Dict[str, DataLoader],
                         dataset_type: str) -> Iterator[UnifiedBatch]:
        """顺序合并策略"""
        
        def sequential_iterator():
            for name, dataloader in dataloaders.items():
                iterator = self._create_single_dataset_iterator(
                    dataloader, dataset_type, name
                )
                
                for batch in iterator:
                    batch.metadata.update({
                        'merge_strategy': 'sequential',
                        'source_dataset': name
                    })
                    yield batch
        
        return sequential_iterator()
    
    def _random_merge(self,
                     dataloaders: Dict[str, DataLoader],
                     dataset_type: str) -> Iterator[UnifiedBatch]:
        """随机合并策略"""
        import random
        
        # 预加载所有批次（注意：这可能消耗大量内存）
        all_batches = []
        
        for name, dataloader in dataloaders.items():
            iterator = self._create_single_dataset_iterator(
                dataloader, dataset_type, name
            )
            
            for batch in iterator:
                batch.metadata.update({
                    'merge_strategy': 'random',
                    'source_dataset': name
                })
                all_batches.append(batch)
        
        # 随机打乱
        random.shuffle(all_batches)
        
        def random_iterator():
            for batch in all_batches:
                yield batch
        
        return random_iterator()
    
    def _size_balanced_merge(self,
                            dataloaders: Dict[str, DataLoader],
                            dataset_type: str) -> Iterator[UnifiedBatch]:
        """按大小平衡的合并策略"""
        
        # 获取每个数据集的大小
        dataset_sizes = {}
        for name, dataloader in dataloaders.items():
            size = len(dataloader) if hasattr(dataloader, '__len__') else float('inf')
            dataset_sizes[name] = size
        
        # 找到最小数据集大小
        min_size = min(s for s in dataset_sizes.values() if s != float('inf'))
        
        def size_balanced_iterator():
            iterators = {}
            for name, dataloader in dataloaders.items():
                iterators[name] = self._create_single_dataset_iterator(
                    dataloader, dataset_type, name
                )
            
            # 每个数据集最多取min_size个批次
            for round_idx in range(min_size):
                for name, iterator in iterators.items():
                    try:
                        batch = next(iterator)
                        batch.metadata.update({
                            'merge_strategy': 'size_balanced',
                            'source_dataset': name,
                            'round_index': round_idx,
                            'max_rounds': min_size
                        })
                        yield batch
                    except StopIteration:
                        # 某个数据集提前结束，继续其他数据集
                        continue
        
        return size_balanced_iterator()
    
    def _create_unified_single_flow(self,
                                   experiment_type: str,
                                   dataset_configs: List[Dict[str, Any]],
                                   split: str,
                                   merge_strategy: BatchMergeStrategy,
                                   **kwargs) -> Iterator[UnifiedBatch]:
        """创建统一的单一数据流"""
        
        # 使用原有DataFactory创建数据加载器
        legacy_dataloaders = self.legacy_factory.create_dataloader_for_experiment(
            experiment_type, dataset_configs, split
        )
        
        # 推断数据集类型
        dataset_type = self._infer_dataset_type_from_configs(dataset_configs)
        
        # 创建合并的迭代器
        return self._create_merged_dataset_iterator(
            legacy_dataloaders, dataset_type, merge_strategy
        )
    
    def _create_unified_multiple_flow(self,
                                     experiment_type: str,
                                     dataset_configs: List[Dict[str, Any]],
                                     split: str,
                                     **kwargs) -> Dict[str, Iterator[UnifiedBatch]]:
        """创建统一格式的多数据流"""
        
        # 使用原有DataFactory创建数据加载器
        legacy_dataloaders = self.legacy_factory.create_dataloader_for_experiment(
            experiment_type, dataset_configs, split
        )
        
        # 为每个数据集创建统一迭代器
        unified_iterators = {}
        for name, dataloader in legacy_dataloaders.items():
            # 从配置中找到对应的数据集类型
            dataset_type = self._find_dataset_type_by_name(name, dataset_configs)
            unified_iterators[name] = self._create_single_dataset_iterator(
                dataloader, dataset_type, name
            )
        
        return unified_iterators
    
    def _create_legacy_compatible_flow(self,
                                      experiment_type: str,
                                      dataset_configs: List[Dict[str, Any]],
                                      split: str,
                                      **kwargs):
        """创建向后兼容的数据流"""
        
        # 使用原有DataFactory，但包装输出
        legacy_dataloaders = self.legacy_factory.create_dataloader_for_experiment(
            experiment_type, dataset_configs, split
        )
        
        # 包装每个DataLoader，使其输出UnifiedBatch
        wrapped_dataloaders = {}
        for name, dataloader in legacy_dataloaders.items():
            dataset_type = self._find_dataset_type_by_name(name, dataset_configs)
            wrapped_dataloaders[name] = self._wrap_legacy_dataloader(
                dataloader, dataset_type, name
            )
        
        return wrapped_dataloaders
    
    # === 辅助方法 ===
    
    def _generate_cache_key(self, *args, **kwargs) -> str:
        """生成缓存键"""
        import hashlib
        key_str = str(args) + str(sorted(kwargs.items()))
        return hashlib.md5(key_str.encode()).hexdigest()[:16]
    
    def _create_dataset_configs(self, 
                               dataset_type: str, 
                               dataset_name: str,
                               **kwargs) -> List[Dict[str, Any]]:
        """创建数据集配置"""
        config = {
            'name': dataset_name,
            'type': dataset_type,
            **kwargs
        }
        return [config]
    
    def _infer_modality(self, dataset_type: str) -> str:
        """从数据集类型推断模态"""
        type_lower = dataset_type.lower()
        if 'text' in type_lower:
            return DataModality.TEXT.value
        elif 'vision' in type_lower or 'image' in type_lower:
            return DataModality.VISION.value
        elif 'multimodal' in type_lower:
            return DataModality.MULTIMODAL.value
        else:
            return DataModality.TEXT.value  # 默认
    
    def _determine_optimal_flow_mode(self,
                                    experiment_type: str,
                                    dataset_configs: List[Dict[str, Any]],
                                    **kwargs) -> DataFlowMode:
        """确定最优的数据流模式"""
        
        num_datasets = len(dataset_configs)
        
        # 单数据集：使用统一单流
        if num_datasets == 1:
            return DataFlowMode.UNIFIED_SINGLE
        
        # 消融研究：使用多流（便于对比）
        if experiment_type in ['ablation', 'comparison']:
            return DataFlowMode.UNIFIED_MULTIPLE
        
        # 长上下文实验：使用单流（避免干扰）
        if experiment_type == 'long_context':
            return DataFlowMode.UNIFIED_SINGLE
        
        # 默认：根据数据集数量决定
        if num_datasets <= 3:
            return DataFlowMode.UNIFIED_SINGLE
        else:
            return DataFlowMode.UNIFIED_MULTIPLE
    
    def _infer_dataset_type_from_configs(self, dataset_configs: List[Dict[str, Any]]) -> str:
        """从配置中推断数据集类型"""
        if not dataset_configs:
            return "text"
        
        # 使用第一个配置的类型
        first_config = dataset_configs[0]
        return first_config.get('type', 'text')
    
    def _find_dataset_type_by_name(self, 
                                   dataset_name: str, 
                                   dataset_configs: List[Dict[str, Any]]) -> str:
        """通过名称找到数据集类型"""
        for config in dataset_configs:
            if config.get('name') == dataset_name:
                return config.get('type', 'text')
        return 'text'  # 默认
    
    def _wrap_legacy_dataloader(self, 
                               dataloader: DataLoader,
                               dataset_type: str,
                               dataset_name: str) -> DataLoader:
        """包装legacy DataLoader使其输出UnifiedBatch"""
        
        original_dataset = dataloader.dataset
        
        class UnifiedBatchDataset(Dataset):
            def __init__(self, original_dataset, dataset_type, dataset_name, factory):
                self.original_dataset = original_dataset
                self.dataset_type = dataset_type
                self.dataset_name = dataset_name
                self.factory = factory
            
            def __len__(self):
                return len(self.original_dataset)
            
            def __getitem__(self, idx):
                original_item = self.original_dataset[idx]
                
                # 转换为UnifiedBatch
                modality = self.factory._infer_modality(self.dataset_type)
                return UnifiedBatch.from_legacy_batch(
                    original_item, modality, self.dataset_name,
                    self.factory.default_validation_level
                )
        
        wrapped_dataset = UnifiedBatchDataset(
            original_dataset, dataset_type, dataset_name, self
        )
        
        # 创建新的DataLoader，保持原有参数
        return DataLoader(
            wrapped_dataset,
            batch_size=dataloader.batch_size,
            shuffle=False,  # 已经在原数据集中处理了
            num_workers=getattr(dataloader, 'num_workers', 0),
            pin_memory=getattr(dataloader, 'pin_memory', False),
            collate_fn=lambda batch: batch[0] if len(batch) == 1 else batch
        )
    
    def _fallback_batch_conversion(self,
                                  batch: Any,
                                  dataset_type: str,
                                  dataset_name: str) -> UnifiedBatch:
        """备用的批转换方法"""
        modality = self._infer_modality(dataset_type)
        return UnifiedBatch.from_legacy_batch(
            batch, modality, dataset_name,
            BatchValidationLevel.NONE  # 备用转换使用宽松验证
        )
    
    # === 兼容性方法（向后兼容原有接口）===
    
    def create_dataloader_for_experiment(self,
                                        experiment_type: str,
                                        dataset_configs: List[Dict[str, Any]],
                                        split: str = 'train') -> Union[Dict[str, DataLoader], Iterator[UnifiedBatch]]:
        """
        向后兼容方法
        
        根据配置决定返回格式：
        - 如果配置要求unified格式，返回UnifiedBatch迭代器
        - 否则返回原有的DataLoader字典格式
        """
        use_unified = self.config.get('use_unified_format', False)
        
        if use_unified:
            return self.create_for_experiment(
                experiment_type, dataset_configs, split,
                flow_mode=DataFlowMode.ADAPTIVE
            )
        else:
            # 调用原有方法
            return self.legacy_factory.create_dataloader_for_experiment(
                experiment_type, dataset_configs, split
            )
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            **self.stats,
            'cache_size': len(self._unified_iterator_cache),
            'processor_adapters': list(self.processor_adapters.keys()),
            'legacy_factory_available': self.legacy_factory is not None
        }
    
    def clear_cache(self):
        """清空缓存"""
        self._unified_iterator_cache.clear()
        self._dataloader_cache.clear()
        self.logger.info("已清空UnifiedDataFactory缓存")


# === 便捷函数 ===
def create_unified_data_factory(config: Dict[str, Any],
                               legacy_factory: Optional[DataFactory] = None) -> UnifiedDataFactory:
    """便捷函数：创建统一数据工厂"""
    return UnifiedDataFactory(config, legacy_factory)


def migrate_from_legacy_factory(legacy_factory: DataFactory) -> UnifiedDataFactory:
    """便捷函数：从原有DataFactory迁移到UnifiedDataFactory"""
    return UnifiedDataFactory(legacy_factory.config, legacy_factory)