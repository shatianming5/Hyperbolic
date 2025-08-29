# 数据处理模块 - Hyperbolic RoPE研究项目

# 导入主要数据集类
from .text.long_context_dataset import (
    LongContextDataset,
    WikiTextLongDataset,
    LongBenchDataset,
    create_text_dataloader
)

from .vision.image_datasets import (
    MultiScaleImageDataset,
    ImageNetDataset,
    GeometricPerturbationDataset,
    RemoteSensingDataset,
    create_vision_dataloader
)

from .multimodal.vlm_datasets import (
    MultimodalDataset,
    ImageTextRetrievalDataset,
    LongTextVQADataset,
    MultiImageVQADataset,
    create_multimodal_dataloader
)

# 导入预处理工具
from .preprocessing import (
    TextPreprocessor,
    ImagePreprocessor,
    MultimodalPreprocessor,
    DataQualityChecker
)

# 导入统一接口
from .data_loader import UnifiedDataLoader
from .data_factory import DataFactory

# 导入新的统一数据系统
from .unified_batch import (
    UnifiedBatch, DataModality, BatchValidationLevel,
    create_text_batch, create_vision_batch, create_multimodal_batch, 
    batch_collate_fn
)
from .unified_data_factory import (
    UnifiedDataFactory, DataFlowMode, BatchMergeStrategy,
    create_unified_data_factory, migrate_from_legacy_factory
)
from .processor_adapters import (
    ProcessorAdapterFactory, TextProcessorAdapter, ImageProcessorAdapter, MultimodalProcessorAdapter,
    adapt_text_processor_output, adapt_image_processor_output, adapt_multimodal_processor_output
)
from .compatibility_layer import (
    CompatibilityLayer, CompatibilityMode, get_compatibility_layer, set_compatibility_mode,
    auto_adapt_batch, auto_adapt_dataloader, check_compatibility, get_migration_suggestions
)

# 版本信息
__version__ = "0.1.0"

# 主要导出
__all__ = [
    # 数据集类
    'LongContextDataset',
    'WikiTextLongDataset',
    'LongBenchDataset',
    'MultiScaleImageDataset',
    'ImageNetDataset',
    'GeometricPerturbationDataset',
    'RemoteSensingDataset',
    'MultimodalDataset',
    'ImageTextRetrievalDataset',
    'LongTextVQADataset',
    'MultiImageVQADataset',
    
    # 数据加载器创建函数
    'create_text_dataloader',
    'create_vision_dataloader',
    'create_multimodal_dataloader',
    
    # 预处理工具
    'TextPreprocessor',
    'ImagePreprocessor',
    'MultimodalPreprocessor',
    'DataQualityChecker',
    
    # 统一接口
    'UnifiedDataLoader',
    'DataFactory',
    
    # 新的统一数据系统
    'UnifiedBatch', 'DataModality', 'BatchValidationLevel',
    'create_text_batch', 'create_vision_batch', 'create_multimodal_batch', 'batch_collate_fn',
    'UnifiedDataFactory', 'DataFlowMode', 'BatchMergeStrategy',
    'create_unified_data_factory', 'migrate_from_legacy_factory',
    'ProcessorAdapterFactory', 'TextProcessorAdapter', 'ImageProcessorAdapter', 'MultimodalProcessorAdapter',
    'adapt_text_processor_output', 'adapt_image_processor_output', 'adapt_multimodal_processor_output',
    'CompatibilityLayer', 'CompatibilityMode', 'get_compatibility_layer', 'set_compatibility_mode',
    'auto_adapt_batch', 'auto_adapt_dataloader', 'check_compatibility', 'get_migration_suggestions'
]