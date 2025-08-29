"""
多模态VLM数据集处理模块

支持的任务：
- 图文检索 (Flickr30k, MSCOCO)
- 长文本VQA 
- 多图时间序列VQA
- 跨模态长程依赖测试
"""

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import json
import random
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from torchvision import transforms


class MultimodalDataset(Dataset):
    """多模态数据集基类"""
    
    def __init__(self,
                 data_path: str,
                 split: str = 'train',
                 max_text_length: int = 512,
                 image_size: int = 224,
                 tokenizer=None):
        
        self.data_path = Path(data_path)
        self.split = split
        self.max_text_length = max_text_length
        self.image_size = image_size
        self.tokenizer = tokenizer
        
        self.data = self._load_data()
        self.image_transform = self._get_image_transform()
        
    def _load_data(self):
        """子类实现具体的数据加载逻辑"""
        raise NotImplementedError
        
    def _get_image_transform(self):
        """获取图像变换"""
        if self.split == 'train':
            return transforms.Compose([
                transforms.Resize((self.image_size, self.image_size)),
                transforms.RandomHorizontalFlip(0.5),
                transforms.ColorJitter(0.1, 0.1, 0.1, 0.05),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
        else:
            return transforms.Compose([
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]


class ImageTextRetrievalDataset(MultimodalDataset):
    """图文检索数据集 (Flickr30k, MSCOCO风格)"""
    
    def _load_data(self):
        """加载图文检索数据"""
        annotation_file = self.data_path / f"annotations_{self.split}.json"
        
        try:
            with open(annotation_file, 'r', encoding='utf-8') as f:
                annotations = json.load(f)
            
            data = []
            for ann in annotations:
                image_path = self.data_path / ann['image_path']
                captions = ann['captions'] if isinstance(ann['captions'], list) else [ann['captions']]
                
                for caption in captions:
                    data.append({
                        'image_path': str(image_path),
                        'caption': caption,
                        'image_id': ann.get('image_id', len(data))
                    })
                    
        except FileNotFoundError:
            print(f"Warning: Annotation file not found at {annotation_file}")
            # 生成模拟数据
            data = self._generate_mock_retrieval_data()
            
        return data
    
    def _generate_mock_retrieval_data(self):
        """生成模拟的图文检索数据"""
        mock_captions = [
            "A person walking in the park during sunset",
            "Two children playing with a ball in the garden", 
            "A cat sitting on a windowsill looking outside",
            "A beautiful mountain landscape with snow-covered peaks",
            "A group of friends having lunch at a cafe",
            "An old building with classic architecture in the city center",
            "A colorful flower garden in full bloom during spring",
            "A busy street scene with cars and pedestrians",
            "A peaceful lake reflecting the surrounding forest",
            "A dog running on the beach near the ocean waves"
        ]
        
        data = []
        for i in range(1000):  # 1000个图文对
            # 创建模拟图像
            mock_image = Image.fromarray(
                np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            )
            
            # 为每张图像创建多个描述
            base_caption = random.choice(mock_captions)
            variations = [
                base_caption,
                f"This image shows {base_caption.lower()}",
                f"In this photo, we can see {base_caption.lower()}",
                f"The scene depicts {base_caption.lower()}"
            ]
            
            for caption in variations:
                data.append({
                    'image': mock_image,
                    'caption': caption,
                    'image_id': i
                })
                
        return data
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # 加载图像
        if 'image' in item:
            image = item['image']
        else:
            try:
                image = Image.open(item['image_path']).convert('RGB')
            except:
                # 创建占位图像
                image = Image.fromarray(
                    np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                )
        
        # 应用图像变换
        if self.image_transform:
            image = self.image_transform(image)
        
        # 处理文本
        caption = item['caption']
        if self.tokenizer:
            text_tokens = self.tokenizer(
                caption,
                max_length=self.max_text_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
        else:
            text_tokens = caption
        
        return {
            'image': image,
            'caption': caption,
            'text_tokens': text_tokens,
            'image_id': item['image_id']
        }


class LongTextVQADataset(MultimodalDataset):
    """长文本VQA数据集"""
    
    def __init__(self,
                 data_path: str,
                 split: str = 'train',
                 max_text_length: int = 4096,  # 支持长文本
                 image_size: int = 224,
                 tokenizer=None,
                 context_lengths: List[int] = [512, 1024, 2048, 4096]):
        
        self.context_lengths = context_lengths
        super().__init__(data_path, split, max_text_length, image_size, tokenizer)
    
    def _load_data(self):
        """加载长文本VQA数据"""
        data_file = self.data_path / f"long_vqa_{self.split}.jsonl"
        
        try:
            data = []
            with open(data_file, 'r', encoding='utf-8') as f:
                for line in f:
                    item = json.loads(line.strip())
                    data.append(item)
        except FileNotFoundError:
            print(f"Warning: Long VQA data not found at {data_file}")
            # 生成模拟数据
            data = self._generate_mock_long_vqa_data()
            
        return data
    
    def _generate_mock_long_vqa_data(self):
        """生成模拟的长文本VQA数据"""
        
        # 基础文本段落
        base_paragraphs = [
            "In the field of renewable energy, solar panels have become increasingly efficient over the past decade. Modern photovoltaic cells can convert sunlight to electricity at rates exceeding 22% efficiency in commercial applications.",
            "Urban planning in the 21st century faces unique challenges with growing populations and limited space. Smart city initiatives integrate technology with infrastructure to optimize resource usage and improve quality of life.",
            "Climate change research indicates that global temperatures have risen by approximately 1.1 degrees Celsius since pre-industrial times. This warming trend has significant implications for weather patterns, sea levels, and ecosystem stability.",
            "Artificial intelligence applications in healthcare have shown promising results in diagnostic imaging, drug discovery, and personalized treatment plans. Machine learning algorithms can analyze complex medical data patterns beyond human capability.",
            "Ocean conservation efforts focus on protecting marine biodiversity while addressing pollution, overfishing, and habitat destruction. Coral reef ecosystems are particularly vulnerable to temperature changes and acidification."
        ]
        
        questions_templates = [
            "What is the efficiency rate mentioned for solar panels?",
            "How much have global temperatures risen according to the text?",
            "What are the main challenges in urban planning discussed?",
            "What applications of AI in healthcare are mentioned?",
            "What factors threaten ocean ecosystems according to the passage?"
        ]
        
        data = []
        
        for i in range(500):  # 500个样本
            # 随机选择上下文长度
            target_length = random.choice(self.context_lengths)
            
            # 构建长文本上下文
            context_parts = []
            current_length = 0
            
            while current_length < target_length:
                # 随机选择和扩展段落
                base_para = random.choice(base_paragraphs)
                
                # 通过重复和变化扩展段落
                expanded_para = base_para
                for _ in range(random.randint(2, 8)):
                    expanded_para += " " + base_para.replace(
                        random.choice(['the', 'and', 'in', 'of', 'to']),
                        random.choice(['this', 'with', 'during', 'from', 'towards'])
                    )
                
                context_parts.append(expanded_para)
                current_length += len(expanded_para)
            
            # 组合上下文
            full_context = " ".join(context_parts)[:target_length]
            
            # 选择问题和答案
            q_idx = i % len(questions_templates)
            question = questions_templates[q_idx]
            
            # 基于问题生成答案
            answers = [
                "22% efficiency",
                "1.1 degrees Celsius", 
                "Growing populations and limited space",
                "Diagnostic imaging, drug discovery, and personalized treatment",
                "Pollution, overfishing, and habitat destruction"
            ]
            answer = answers[q_idx]
            
            # 创建模拟图像
            mock_image = Image.fromarray(
                np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            )
            
            data.append({
                'image': mock_image,
                'context': full_context,
                'question': question,
                'answer': answer,
                'context_length': len(full_context),
                'sample_id': i
            })
        
        return data
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # 处理图像
        image = item['image']
        if self.image_transform:
            image = self.image_transform(image)
        
        # 构建完整的输入文本 (上下文 + 问题)
        full_text = f"Context: {item['context']}\n\nQuestion: {item['question']}\n\nAnswer:"
        
        # 处理文本
        if self.tokenizer:
            text_tokens = self.tokenizer(
                full_text,
                max_length=self.max_text_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
        else:
            text_tokens = full_text
        
        return {
            'image': image,
            'full_text': full_text,
            'text_tokens': text_tokens,
            'answer': item['answer'],
            'context_length': item['context_length'],
            'sample_id': item['sample_id']
        }


class MultiImageVQADataset(MultimodalDataset):
    """多图时间序列VQA数据集 - 测试跨图像长程依赖"""
    
    def __init__(self,
                 data_path: str,
                 split: str = 'train',
                 max_text_length: int = 1024,
                 image_size: int = 224,
                 tokenizer=None,
                 max_images: int = 8):
        
        self.max_images = max_images
        super().__init__(data_path, split, max_text_length, image_size, tokenizer)
    
    def _load_data(self):
        """加载多图VQA数据"""
        # 生成模拟的多图序列数据
        return self._generate_mock_multi_image_data()
    
    def _generate_mock_multi_image_data(self):
        """生成模拟的多图VQA数据"""
        
        # 时间序列场景模板
        scenarios = [
            {
                'description': "A person's daily routine from morning to evening",
                'stages': ['waking up', 'having breakfast', 'going to work', 'lunch break', 'afternoon work', 'commuting home', 'dinner time', 'evening relaxation'],
                'questions': [
                    "What activity happens after breakfast?",
                    "How many work-related activities are shown?", 
                    "What is the person doing in the evening?",
                    "What happens between lunch and dinner?"
                ]
            },
            {
                'description': "Seasonal changes in a garden throughout the year",
                'stages': ['winter dormancy', 'spring budding', 'early summer growth', 'mid summer blooming', 'late summer harvest', 'autumn colors', 'late autumn cleanup', 'winter preparation'],
                'questions': [
                    "In which season do we see the most blooms?",
                    "What happens after the harvest period?",
                    "How does the garden change from spring to summer?",
                    "What preparation is shown for winter?"
                ]
            },
            {
                'description': "Construction progress of a building over months",
                'stages': ['site preparation', 'foundation laying', 'frame construction', 'wall building', 'roofing work', 'interior framing', 'finishing work', 'final touches'],
                'questions': [
                    "What happens after the foundation is completed?",
                    "How many construction phases are shown?",
                    "What is the final step in the construction?",
                    "What work happens before the roofing?"
                ]
            }
        ]
        
        data = []
        
        for i in range(300):  # 300个多图序列
            scenario = random.choice(scenarios)
            
            # 随机选择序列长度
            num_images = random.randint(4, self.max_images)
            selected_stages = random.sample(scenario['stages'], num_images)
            
            # 为每个阶段创建图像
            images = []
            image_descriptions = []
            
            for stage in selected_stages:
                # 创建模拟图像
                mock_image = Image.fromarray(
                    np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                )
                images.append(mock_image)
                image_descriptions.append(stage)
            
            # 选择问题
            question = random.choice(scenario['questions'])
            
            # 基于问题和场景生成答案
            if "after" in question.lower():
                answer = "The next stage in the sequence"
            elif "how many" in question.lower():
                answer = f"{num_images} stages"
            elif "final" in question.lower() or "last" in question.lower():
                answer = selected_stages[-1]
            else:
                answer = "Based on the image sequence progression"
            
            data.append({
                'images': images,
                'image_descriptions': image_descriptions,
                'scenario': scenario['description'],
                'question': question,
                'answer': answer,
                'num_images': num_images,
                'sample_id': i
            })
        
        return data
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # 处理图像序列
        processed_images = []
        for img in item['images']:
            if self.image_transform:
                processed_img = self.image_transform(img)
            else:
                processed_img = transforms.ToTensor()(img)
            processed_images.append(processed_img)
        
        # padding到最大长度
        while len(processed_images) < self.max_images:
            # 添加零图像作为padding
            zero_img = torch.zeros_like(processed_images[0])
            processed_images.append(zero_img)
        
        images_tensor = torch.stack(processed_images)
        
        # 构建文本描述
        descriptions_text = " -> ".join(item['image_descriptions'])
        full_text = f"Image sequence: {descriptions_text}\nQuestion: {item['question']}\nAnswer:"
        
        # 处理文本
        if self.tokenizer:
            text_tokens = self.tokenizer(
                full_text,
                max_length=self.max_text_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
        else:
            text_tokens = full_text
        
        # 创建attention mask标记有效图像
        image_mask = torch.zeros(self.max_images)
        image_mask[:item['num_images']] = 1
        
        return {
            'images': images_tensor,
            'image_mask': image_mask,
            'full_text': full_text,
            'text_tokens': text_tokens,
            'answer': item['answer'],
            'num_images': item['num_images'],
            'sample_id': item['sample_id']
        }


def create_multimodal_dataloader(dataset_type: str,
                               data_path: str,
                               batch_size: int = 16,
                               max_text_length: int = 512,
                               image_size: int = 224,
                               split: str = 'train',
                               tokenizer=None,
                               **kwargs) -> DataLoader:
    """创建多模态数据加载器"""
    
    dataset_classes = {
        'image_text_retrieval': ImageTextRetrievalDataset,
        'long_text_vqa': LongTextVQADataset,
        'multi_image_vqa': MultiImageVQADataset
    }
    
    if dataset_type not in dataset_classes:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
    
    dataset_class = dataset_classes[dataset_type]
    
    dataset = dataset_class(
        data_path=data_path,
        split=split,
        max_text_length=max_text_length,
        image_size=image_size,
        tokenizer=tokenizer,
        **kwargs
    )
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=4,
        pin_memory=True,
        drop_last=(split == 'train')
    )


# 导出主要类和函数
__all__ = [
    'MultimodalDataset',
    'ImageTextRetrievalDataset',
    'LongTextVQADataset', 
    'MultiImageVQADataset',
    'create_multimodal_dataloader'
]