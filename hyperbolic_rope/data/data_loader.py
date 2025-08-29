"""
统一数据加载器接口

利用现有数据集和代码，为H2-RoPE研究提供统一的数据加载接口：
- 文本数据集：WikiText, The Pile, LongBench等
- 视觉数据集：ImageNet, COCO, ADE20K等  
- 多模态数据集：Flickr30k, MS-COCO Captions等
"""

import torch
from torch.utils.data import DataLoader, Dataset
from typing import Dict, Any, Optional, List, Union
import os
from pathlib import Path
import logging

# 导入各种数据集类
from .text.long_context_dataset import (
    WikiTextLongDataset, 
    LongBenchDataset,
    create_text_dataloader
)
from .vision.image_datasets import (
    ImageNetDataset,
    GeometricPerturbationDataset, 
    create_vision_dataloader
)
from .multimodal.vlm_datasets import (
    ImageTextRetrievalDataset,
    LongTextVQADataset,
    MultiImageVQADataset,
    create_multimodal_dataloader
)


class UnifiedDataLoader:
    """统一数据加载器 - 整合所有数据集类型"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # 数据集路径配置
        self.data_paths = config.get('data_paths', {})
        self.batch_size = config.get('batch_size', 32)
        self.num_workers = config.get('num_workers', 4)
        
    def create_dataloader(self, 
                         dataset_type: str,
                         dataset_name: str, 
                         split: str = 'train',
                         **kwargs) -> DataLoader:
        """创建指定类型的数据加载器"""
        
        if dataset_type == 'text':
            return self._create_text_dataloader(dataset_name, split, **kwargs)
        elif dataset_type == 'vision':
            return self._create_vision_dataloader(dataset_name, split, **kwargs)  
        elif dataset_type == 'multimodal':
            return self._create_multimodal_dataloader(dataset_name, split, **kwargs)
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")
    
    def _create_text_dataloader(self, 
                               dataset_name: str, 
                               split: str,
                               **kwargs) -> DataLoader:
        """创建文本数据加载器"""
        
        # 获取数据路径
        data_path = self._get_data_path('text', dataset_name)
        
        # 设置默认参数
        text_config = {
            'batch_size': kwargs.get('batch_size', self.batch_size),
            'max_length': kwargs.get('max_length', 32768),
            'tokenizer': kwargs.get('tokenizer', None),
            'split': split
        }
        
        if dataset_name in ['wikitext', 'wikitext-103']:
            return create_text_dataloader(
                dataset_type='wikitext',
                data_path=data_path,
                **text_config
            )
        
        elif dataset_name in ['longbench', 'narrativeqa', 'qasper', 'booksum']:
            task_name = dataset_name if dataset_name != 'longbench' else 'narrativeqa'
            return create_text_dataloader(
                dataset_type='longbench',
                data_path=data_path,
                task_name=task_name,
                **text_config
            )
        
        elif dataset_name == 'pile':
            # The Pile数据集处理
            return self._create_pile_dataloader(data_path, split, **text_config)
        
        else:
            raise ValueError(f"Unknown text dataset: {dataset_name}")
    
    def _create_vision_dataloader(self, 
                                 dataset_name: str,
                                 split: str, 
                                 **kwargs) -> DataLoader:
        """创建视觉数据加载器"""
        
        data_path = self._get_data_path('vision', dataset_name)
        
        vision_config = {
            'batch_size': kwargs.get('batch_size', self.batch_size),
            'image_size': kwargs.get('image_size', 224),
            'split': split
        }
        
        if dataset_name in ['imagenet', 'imagenet-1k']:
            return create_vision_dataloader(
                dataset_type='imagenet',
                data_path=data_path,
                **vision_config
            )
        
        elif dataset_name == 'coco':
            return self._create_coco_dataloader(data_path, split, **vision_config)
        
        elif dataset_name == 'ade20k':
            return self._create_ade20k_dataloader(data_path, split, **vision_config)
        
        elif dataset_name == 'geometric_test':
            # 基于现有数据集创建几何测试版本
            base_dataset = ImageNetDataset(
                data_path=data_path,
                split=split,
                base_size=vision_config['image_size']
            )
            return create_vision_dataloader(
                dataset_type='geometric_perturbation',
                data_path=data_path,
                base_dataset=base_dataset,
                **vision_config
            )
        
        else:
            raise ValueError(f"Unknown vision dataset: {dataset_name}")
    
    def _create_multimodal_dataloader(self,
                                     dataset_name: str,
                                     split: str,
                                     **kwargs) -> DataLoader:
        """创建多模态数据加载器"""
        
        data_path = self._get_data_path('multimodal', dataset_name)
        
        multimodal_config = {
            'batch_size': kwargs.get('batch_size', self.batch_size // 2),  # 多模态数据更大
            'max_text_length': kwargs.get('max_text_length', 512),
            'image_size': kwargs.get('image_size', 224),
            'split': split,
            'tokenizer': kwargs.get('tokenizer', None)
        }
        
        if dataset_name in ['flickr30k', 'mscoco_captions']:
            return create_multimodal_dataloader(
                dataset_type='image_text_retrieval',
                data_path=data_path,
                **multimodal_config
            )
        
        elif dataset_name == 'long_vqa':
            multimodal_config['max_text_length'] = 4096  # 支持长文本
            return create_multimodal_dataloader(
                dataset_type='long_text_vqa',
                data_path=data_path,
                **multimodal_config
            )
        
        elif dataset_name == 'multi_image_vqa':
            return create_multimodal_dataloader(
                dataset_type='multi_image_vqa',
                data_path=data_path,
                max_images=8,
                **multimodal_config
            )
        
        else:
            raise ValueError(f"Unknown multimodal dataset: {dataset_name}")
    
    def _get_data_path(self, data_type: str, dataset_name: str) -> str:
        """获取数据集路径"""
        
        # 首先检查配置文件中的路径
        if data_type in self.data_paths and dataset_name in self.data_paths[data_type]:
            return self.data_paths[data_type][dataset_name]
        
        # 使用默认路径模式
        default_paths = {
            'text': {
                'wikitext': '/data/text/wikitext-103',
                'wikitext-103': '/data/text/wikitext-103',
                'pile': '/data/text/pile',
                'longbench': '/data/text/longbench',
                'narrativeqa': '/data/text/longbench',
                'qasper': '/data/text/longbench',
                'booksum': '/data/text/longbench'
            },
            'vision': {
                'imagenet': '/data/vision/imagenet',
                'imagenet-1k': '/data/vision/imagenet',
                'coco': '/data/vision/coco',
                'ade20k': '/data/vision/ade20k'
            },
            'multimodal': {
                'flickr30k': '/data/multimodal/flickr30k',
                'mscoco_captions': '/data/multimodal/mscoco_captions',
                'long_vqa': '/data/multimodal/long_vqa',
                'multi_image_vqa': '/data/multimodal/multi_image_vqa'
            }
        }
        
        if data_type in default_paths and dataset_name in default_paths[data_type]:
            path = default_paths[data_type][dataset_name]
            
            # 检查路径是否存在，如果不存在给出警告
            if not os.path.exists(path):
                self.logger.warning(f"Dataset path {path} does not exist. "
                                  f"Please check data_paths configuration.")
            
            return path
        
        raise ValueError(f"No path configured for {data_type}/{dataset_name}")
    
    def _create_pile_dataloader(self, data_path: str, split: str, **config) -> DataLoader:
        """创建The Pile数据加载器"""
        
        try:
            # 尝试使用datasets库加载The Pile
            from datasets import load_dataset
            
            dataset = load_dataset("EleutherAI/pile", split=split, streaming=True)
            
            # 包装为PyTorch Dataset
            class PileDataset(Dataset):
                def __init__(self, hf_dataset, max_length=32768, tokenizer=None):
                    self.dataset = hf_dataset
                    self.max_length = max_length
                    self.tokenizer = tokenizer
                    # 缓存一些样本用于长度估计
                    self.samples = []
                    for i, sample in enumerate(dataset):
                        self.samples.append(sample)
                        if i >= 1000:  # 只缓存1000个样本
                            break
                
                def __len__(self):
                    return len(self.samples)
                
                def __getitem__(self, idx):
                    sample = self.samples[idx]
                    text = sample['text']
                    
                    # 截断到最大长度
                    if len(text) > self.max_length:
                        text = text[:self.max_length]
                    
                    return {
                        'text': text,
                        'length': len(text),
                        'meta': sample.get('meta', {})
                    }
            
            pile_dataset = PileDataset(
                dataset, 
                max_length=config.get('max_length', 32768),
                tokenizer=config.get('tokenizer')
            )
            
            return DataLoader(
                pile_dataset,
                batch_size=config.get('batch_size', self.batch_size),
                shuffle=(split == 'train'),
                num_workers=self.num_workers,
                pin_memory=True
            )
            
        except ImportError:
            self.logger.warning("datasets library not available, using fallback for The Pile")
            # 使用本地文件加载
            return self._create_pile_fallback_dataloader(data_path, split, **config)
    
    def _create_pile_fallback_dataloader(self, data_path: str, split: str, **config) -> DataLoader:
        """The Pile数据集的后备加载方案"""
        
        class SimplePileDataset(Dataset):
            def __init__(self, data_path, split, max_length=32768):
                self.data_path = Path(data_path)
                self.split = split
                self.max_length = max_length
                
                # 查找数据文件
                self.data_files = list(self.data_path.glob(f"*{split}*.txt"))
                if not self.data_files:
                    self.data_files = list(self.data_path.glob("*.txt"))
                
                if not self.data_files:
                    raise FileNotFoundError(f"No data files found in {data_path}")
                
                self.texts = self._load_texts()
            
            def _load_texts(self):
                texts = []
                for file_path in self.data_files[:5]:  # 限制文件数量
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            content = f.read()
                            
                        # 按段落分割
                        paragraphs = content.split('\n\n')
                        for para in paragraphs:
                            if len(para.strip()) > 100:  # 过滤太短的段落
                                texts.append(para.strip())
                                if len(texts) >= 10000:  # 限制总量
                                    return texts
                    except Exception as e:
                        self.logger.warning(f"Failed to load {file_path}: {e}")
                
                return texts
            
            def __len__(self):
                return len(self.texts)
            
            def __getitem__(self, idx):
                text = self.texts[idx]
                if len(text) > self.max_length:
                    text = text[:self.max_length]
                
                return {
                    'text': text,
                    'length': len(text)
                }
        
        dataset = SimplePileDataset(
            data_path, 
            split, 
            max_length=config.get('max_length', 32768)
        )
        
        return DataLoader(
            dataset,
            batch_size=config.get('batch_size', self.batch_size),
            shuffle=(split == 'train'),
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def _create_coco_dataloader(self, data_path: str, split: str, **config) -> DataLoader:
        """创建COCO数据加载器"""
        
        try:
            from torchvision.datasets import CocoDetection
            from torchvision import transforms
            
            # COCO数据集路径结构
            if split == 'train':
                img_folder = os.path.join(data_path, 'train2017')
                ann_file = os.path.join(data_path, 'annotations/instances_train2017.json')
            else:
                img_folder = os.path.join(data_path, 'val2017')  
                ann_file = os.path.join(data_path, 'annotations/instances_val2017.json')
            
            # 创建变换
            image_size = config.get('image_size', 224)
            transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
            
            dataset = CocoDetection(
                root=img_folder,
                annFile=ann_file, 
                transform=transform
            )
            
            return DataLoader(
                dataset,
                batch_size=config.get('batch_size', self.batch_size),
                shuffle=(split == 'train'),
                num_workers=self.num_workers,
                pin_memory=True,
                collate_fn=self._coco_collate_fn
            )
            
        except Exception as e:
            self.logger.error(f"Failed to create COCO dataloader: {e}")
            # 返回ImageNet作为后备
            return self._create_vision_dataloader('imagenet', split, **config)
    
    def _create_ade20k_dataloader(self, data_path: str, split: str, **config) -> DataLoader:
        """创建ADE20K数据加载器"""
        
        try:
            # ADE20K通常需要自定义Dataset类
            from torchvision import transforms
            
            class ADE20KDataset(Dataset):
                def __init__(self, data_path, split, image_size=224):
                    self.data_path = Path(data_path)
                    self.split = split
                    self.image_size = image_size
                    
                    # 查找图像文件
                    img_dir = self.data_path / 'images' / split
                    if not img_dir.exists():
                        img_dir = self.data_path / split / 'images'
                    
                    self.image_files = list(img_dir.glob('*.jpg'))
                    if not self.image_files:
                        raise FileNotFoundError(f"No images found in {img_dir}")
                    
                    self.transform = transforms.Compose([
                        transforms.Resize((image_size, image_size)),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                           std=[0.229, 0.224, 0.225])
                    ])
                
                def __len__(self):
                    return len(self.image_files)
                
                def __getitem__(self, idx):
                    img_path = self.image_files[idx]
                    image = Image.open(img_path).convert('RGB')
                    
                    if self.transform:
                        image = self.transform(image)
                    
                    return {
                        'image': image,
                        'path': str(img_path),
                        'filename': img_path.name
                    }
            
            dataset = ADE20KDataset(
                data_path, 
                split, 
                image_size=config.get('image_size', 224)
            )
            
            return DataLoader(
                dataset,
                batch_size=config.get('batch_size', self.batch_size),
                shuffle=(split == 'train'),
                num_workers=self.num_workers,
                pin_memory=True
            )
            
        except Exception as e:
            self.logger.error(f"Failed to create ADE20K dataloader: {e}")
            # 返回ImageNet作为后备
            return self._create_vision_dataloader('imagenet', split, **config)
    
    def _coco_collate_fn(self, batch):
        """COCO数据集的collate函数"""
        images = [item[0] for item in batch]
        targets = [item[1] for item in batch]
        
        return {
            'images': torch.stack(images),
            'targets': targets
        }
    
    def get_dataset_info(self, dataset_type: str, dataset_name: str) -> Dict[str, Any]:
        """获取数据集信息"""
        
        dataset_info = {
            'text': {
                'wikitext': {
                    'description': 'WikiText-103 long text dataset',
                    'typical_length': '32K tokens',
                    'task': 'language modeling'
                },
                'pile': {
                    'description': 'The Pile diverse text dataset', 
                    'typical_length': 'variable, up to 64K tokens',
                    'task': 'language modeling'
                },
                'longbench': {
                    'description': 'Long context evaluation benchmark',
                    'typical_length': '16K-32K tokens', 
                    'task': 'question answering, summarization'
                }
            },
            'vision': {
                'imagenet': {
                    'description': 'ImageNet-1K classification dataset',
                    'resolution': '224x224 (train) -> 384/448/512 (test)',
                    'task': 'image classification'
                },
                'coco': {
                    'description': 'COCO object detection dataset',
                    'resolution': 'variable -> 224/384/512',
                    'task': 'object detection'
                },
                'ade20k': {
                    'description': 'ADE20K semantic segmentation dataset',
                    'resolution': 'variable -> 224/384/512', 
                    'task': 'semantic segmentation'
                }
            },
            'multimodal': {
                'flickr30k': {
                    'description': 'Flickr30K image-text dataset',
                    'modalities': 'image + caption',
                    'task': 'image-text retrieval'
                },
                'mscoco_captions': {
                    'description': 'MS-COCO Captions dataset',
                    'modalities': 'image + multiple captions',
                    'task': 'image-text retrieval'
                }
            }
        }
        
        return dataset_info.get(dataset_type, {}).get(dataset_name, {})


# 导出主要类
__all__ = [
    'UnifiedDataLoader'
]