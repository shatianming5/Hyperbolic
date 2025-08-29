"""
数据工厂 - 统一数据处理入口

为H2-RoPE研究提供一站式数据处理服务：
- 自动数据集检测和加载
- 智能预处理和质量控制
- 多尺度和长上下文处理
- 实验配置驱动的数据管道
"""

import torch
from torch.utils.data import DataLoader
from typing import Dict, Any, List, Optional, Tuple, Union
import logging
import os
from pathlib import Path
import json

from .data_loader import UnifiedDataLoader
from .preprocessing import TextPreprocessor, ImagePreprocessor, MultimodalPreprocessor, DataQualityChecker
from transformers import AutoTokenizer


class DataFactory:
    """数据工厂 - 统一数据处理接口"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # 初始化核心组件
        self.unified_loader = UnifiedDataLoader(config)
        self.quality_checker = DataQualityChecker()
        
        # 初始化预处理器
        self._init_preprocessors()
        
        # 缓存已创建的数据加载器
        self._dataloader_cache = {}
        
    def _init_preprocessors(self):
        """初始化预处理器"""
        
        # 文本预处理器
        tokenizer_config = self.config.get('tokenizer', {})
        tokenizer_name = tokenizer_config.get('name', 'bert-base-uncased')
        max_length = tokenizer_config.get('max_length', 512)
        
        try:
            self.text_processor = TextPreprocessor(
                tokenizer_name=tokenizer_name,
                max_length=max_length,
                padding=True,
                truncation=True
            )
            self.tokenizer = self.text_processor.tokenizer
        except Exception as e:
            self.logger.warning(f"Failed to initialize tokenizer {tokenizer_name}: {e}")
            # 使用简单的tokenizer作为后备
            self.text_processor = None
            self.tokenizer = None
        
        # 图像预处理器
        image_config = self.config.get('image', {})
        base_size = image_config.get('base_size', 224)
        mean = image_config.get('mean', [0.485, 0.456, 0.406])
        std = image_config.get('std', [0.229, 0.224, 0.225])
        
        self.image_processor = ImagePreprocessor(
            base_size=base_size,
            mean=mean,
            std=std
        )
        
        # 多模态预处理器
        if self.text_processor:
            self.multimodal_processor = MultimodalPreprocessor(
                self.text_processor,
                self.image_processor
            )
        else:
            self.multimodal_processor = None
    
    def create_dataloader_for_experiment(self, 
                                        experiment_type: str,
                                        dataset_configs: List[Dict[str, Any]],
                                        split: str = 'train') -> Dict[str, DataLoader]:
        """为特定实验类型创建数据加载器"""
        
        dataloaders = {}
        
        for dataset_config in dataset_configs:
            dataset_name = dataset_config['name']
            dataset_type = dataset_config['type']
            
            # 检查缓存
            cache_key = f"{dataset_type}_{dataset_name}_{split}"
            if cache_key in self._dataloader_cache:
                dataloaders[dataset_name] = self._dataloader_cache[cache_key]
                continue
            
            # 根据实验类型调整配置
            adjusted_config = self._adjust_config_for_experiment(
                experiment_type, dataset_config, split
            )
            
            try:
                dataloader = self.unified_loader.create_dataloader(
                    dataset_type=dataset_type,
                    dataset_name=dataset_name,
                    split=split,
                    tokenizer=self.tokenizer,
                    **adjusted_config
                )
                
                dataloaders[dataset_name] = dataloader
                self._dataloader_cache[cache_key] = dataloader
                
                self.logger.info(f"Created dataloader for {dataset_name} ({experiment_type})")
                
            except Exception as e:
                self.logger.error(f"Failed to create dataloader for {dataset_name}: {e}")
                # 尝试创建后备数据加载器
                fallback_loader = self._create_fallback_dataloader(
                    dataset_type, dataset_name, split, adjusted_config
                )
                if fallback_loader:
                    dataloaders[dataset_name] = fallback_loader
        
        return dataloaders
    
    def _adjust_config_for_experiment(self, 
                                    experiment_type: str,
                                    dataset_config: Dict[str, Any],
                                    split: str) -> Dict[str, Any]:
        """根据实验类型调整数据配置"""
        
        adjusted_config = dataset_config.copy()
        
        if experiment_type == 'long_context':
            # 长上下文实验配置
            adjusted_config.update({
                'max_length': 32768,
                'batch_size': max(1, adjusted_config.get('batch_size', 4) // 4)  # 减小batch size
            })
            
        elif experiment_type == 'resolution_extrapolation':
            # 分辨率外推实验配置
            base_size = adjusted_config.get('image_size', 224)
            if split == 'test':
                # 测试时使用多个尺度
                adjusted_config['test_sizes'] = [base_size, base_size * 2, base_size * 3]
            
        elif experiment_type == 'multimodal_alignment':
            # 多模态对齐实验配置
            adjusted_config.update({
                'max_text_length': 2048,
                'max_images': 8,
                'batch_size': max(1, adjusted_config.get('batch_size', 8) // 2)
            })
            
        elif experiment_type == 'ablation_study':
            # 消融研究配置
            adjusted_config.update({
                'augment': False,  # 关闭数据增强以获得一致结果
                'deterministic': True
            })
        
        return adjusted_config
    
    def _create_fallback_dataloader(self, 
                                  dataset_type: str,
                                  dataset_name: str,
                                  split: str,
                                  config: Dict[str, Any]) -> Optional[DataLoader]:
        """创建后备数据加载器"""
        
        self.logger.info(f"Creating fallback dataloader for {dataset_name}")
        
        if dataset_type == 'text':
            # 文本数据后备：使用WikiText
            if dataset_name != 'wikitext':
                try:
                    return self.unified_loader.create_dataloader(
                        dataset_type='text',
                        dataset_name='wikitext',
                        split=split,
                        tokenizer=self.tokenizer,
                        **config
                    )
                except:
                    pass
        
        elif dataset_type == 'vision':
            # 视觉数据后备：使用ImageNet
            if dataset_name != 'imagenet':
                try:
                    return self.unified_loader.create_dataloader(
                        dataset_type='vision', 
                        dataset_name='imagenet',
                        split=split,
                        **config
                    )
                except:
                    pass
        
        elif dataset_type == 'multimodal':
            # 多模态数据后备：使用合成的图文对
            try:
                return self._create_synthetic_multimodal_fallback(split, config)
            except:
                pass
        
        return None
    
    def _create_synthetic_multimodal_fallback(self, 
                                            split: str, 
                                            config: Dict[str, Any]) -> DataLoader:
        """创建合成多模态后备数据"""
        
        from PIL import Image
        import numpy as np
        from torch.utils.data import Dataset
        
        class FallbackMultimodalDataset(Dataset):
            def __init__(self, size=1000, image_size=224):
                self.size = size
                self.image_size = image_size
                
                # 简单的图文对
                self.captions = [
                    "A simple geometric pattern",
                    "Colorful shapes on a white background", 
                    "Abstract artistic composition",
                    "Minimal design elements",
                    "Basic visual structure"
                ] * (size // 5 + 1)
            
            def __len__(self):
                return self.size
            
            def __getitem__(self, idx):
                # 创建简单的几何图像
                img_array = np.random.randint(0, 255, (self.image_size, self.image_size, 3), dtype=np.uint8)
                image = Image.fromarray(img_array)
                
                caption = self.captions[idx % len(self.captions)]
                
                return {
                    'image': image,
                    'caption': caption,
                    'image_id': idx
                }
        
        dataset = FallbackMultimodalDataset(
            size=config.get('size', 1000),
            image_size=config.get('image_size', 224)
        )
        
        return DataLoader(
            dataset,
            batch_size=config.get('batch_size', 8),
            shuffle=(split == 'train'),
            num_workers=2,
            pin_memory=True
        )
    
    def validate_data_pipeline(self, 
                             dataloaders: Dict[str, DataLoader],
                             num_samples: int = 10) -> Dict[str, Any]:
        """验证数据管道"""
        
        validation_results = {}
        
        for name, dataloader in dataloaders.items():
            try:
                # 测试数据加载
                sample_count = 0
                total_time = 0
                
                import time
                start_time = time.time()
                
                for batch_idx, batch in enumerate(dataloader):
                    if batch_idx >= num_samples:
                        break
                    
                    sample_count += len(batch) if isinstance(batch, (list, tuple)) else 1
                    
                    # 检查batch结构
                    if isinstance(batch, dict):
                        batch_info = {key: type(value).__name__ for key, value in batch.items()}
                    else:
                        batch_info = type(batch).__name__
                    
                    if batch_idx == 0:
                        first_batch_info = batch_info
                
                total_time = time.time() - start_time
                
                validation_results[name] = {
                    'status': 'success',
                    'samples_tested': sample_count,
                    'avg_time_per_batch': total_time / min(num_samples, len(dataloader)),
                    'batch_structure': first_batch_info,
                    'dataloader_length': len(dataloader)
                }
                
            except Exception as e:
                validation_results[name] = {
                    'status': 'failed',
                    'error': str(e)
                }
                self.logger.error(f"Validation failed for {name}: {e}")
        
        return validation_results
    
    def get_experiment_data_summary(self, experiment_config: Dict[str, Any]) -> Dict[str, Any]:
        """获取实验数据摘要"""
        
        experiment_type = experiment_config.get('type', 'default')
        datasets = experiment_config.get('datasets', [])
        
        summary = {
            'experiment_type': experiment_type,
            'total_datasets': len(datasets),
            'dataset_breakdown': {
                'text': 0,
                'vision': 0, 
                'multimodal': 0
            },
            'estimated_requirements': {
                'memory': 'N/A',
                'disk_space': 'N/A',
                'training_time': 'N/A'
            },
            'datasets': {}
        }
        
        for dataset_config in datasets:
            dataset_type = dataset_config.get('type', 'unknown')
            dataset_name = dataset_config.get('name', 'unknown')
            
            summary['dataset_breakdown'][dataset_type] = summary['dataset_breakdown'].get(dataset_type, 0) + 1
            
            # 获取数据集信息
            dataset_info = self.unified_loader.get_dataset_info(dataset_type, dataset_name)
            summary['datasets'][dataset_name] = dataset_info
        
        # 估算资源需求
        if experiment_type == 'long_context':
            summary['estimated_requirements'].update({
                'memory': '16-32GB GPU memory',
                'disk_space': '100-500GB',
                'training_time': '1-7 days'
            })
        elif experiment_type == 'resolution_extrapolation':
            summary['estimated_requirements'].update({
                'memory': '8-16GB GPU memory',
                'disk_space': '50-200GB', 
                'training_time': '12-48 hours'
            })
        elif experiment_type == 'multimodal_alignment':
            summary['estimated_requirements'].update({
                'memory': '12-24GB GPU memory',
                'disk_space': '200-1TB',
                'training_time': '2-5 days'
            })
        
        return summary
    
    def save_data_config(self, filepath: str):
        """保存数据配置"""
        
        config_to_save = {
            'data_paths': self.config.get('data_paths', {}),
            'tokenizer': self.config.get('tokenizer', {}),
            'image': self.config.get('image', {}),
            'batch_size': self.config.get('batch_size', 32),
            'num_workers': self.config.get('num_workers', 4)
        }
        
        with open(filepath, 'w') as f:
            json.dump(config_to_save, f, indent=2)
        
        self.logger.info(f"Data configuration saved to {filepath}")
    
    @classmethod
    def from_config_file(cls, config_path: str) -> 'DataFactory':
        """从配置文件创建DataFactory"""
        
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        return cls(config)


# 导出主要类
__all__ = [
    'DataFactory'
]