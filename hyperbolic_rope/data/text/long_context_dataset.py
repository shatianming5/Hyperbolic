"""
长上下文文本数据集处理模块

支持的数据集：
- WikiText-103, PG-19 (长篇文本)
- The Pile 长文切片
- 合成长依赖任务 (needle-in-haystack, passkey copying)
- 长文问答 (LongBench, NarrativeQA, BookSum)
- 多跳推理 (HotpotQA扩展版)
"""

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Optional, Tuple, Union
import json
import random
from pathlib import Path


class LongContextDataset(Dataset):
    """长上下文数据集基类"""
    
    def __init__(self, 
                 data_path: str,
                 max_length: int = 32768,
                 tokenizer=None,
                 split: str = 'train'):
        self.data_path = Path(data_path)
        self.max_length = max_length
        self.tokenizer = tokenizer
        self.split = split
        self.data = self._load_data()
        
    def _load_data(self):
        """子类实现具体的数据加载逻辑"""
        raise NotImplementedError
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        return self.data[idx]


class SyntheticLongDependencyDataset(LongContextDataset):
    """合成长依赖数据集 - needle-in-haystack, passkey copying等"""
    
    def __init__(self, 
                 num_samples: int = 10000,
                 max_length: int = 32768,
                 tokenizer=None,
                 dependency_distances: List[int] = [1024, 4096, 16384, 65536],
                 task_type: str = 'needle'):
        
        self.num_samples = num_samples
        self.dependency_distances = dependency_distances
        self.task_type = task_type
        super().__init__('synthetic', max_length, tokenizer, 'train')
        
    def _load_data(self):
        """生成合成长依赖任务数据"""
        data = []
        
        for _ in range(self.num_samples):
            # 随机选择依赖距离
            distance = random.choice(self.dependency_distances)
            
            if self.task_type == 'needle':
                sample = self._generate_needle_task(distance)
            elif self.task_type == 'passkey':
                sample = self._generate_passkey_task(distance)
            elif self.task_type == 'bracket_matching':
                sample = self._generate_bracket_task(distance)
            else:
                raise ValueError(f"Unknown task type: {self.task_type}")
                
            data.append({
                'text': sample['text'],
                'target': sample['target'],
                'distance': distance,
                'task_type': self.task_type
            })
            
        return data
    
    def _generate_needle_task(self, distance: int) -> Dict[str, str]:
        """生成needle-in-haystack任务"""
        # 随机生成目标信息
        target_info = f"The magic number is {random.randint(10000, 99999)}"
        
        # 生成干扰文本
        haystack_text = self._generate_distractor_text(distance - len(target_info) - 100)
        
        # 在随机位置插入目标信息
        insert_pos = random.randint(100, len(haystack_text) - 100)
        text = haystack_text[:insert_pos] + " " + target_info + " " + haystack_text[insert_pos:]
        
        # 在末尾添加问题
        question = " What is the magic number mentioned in the text?"
        text += question
        
        return {
            'text': text,
            'target': target_info.split()[-1]  # 提取数字
        }
    
    def _generate_passkey_task(self, distance: int) -> Dict[str, str]:
        """生成passkey copying任务"""
        passkey = f"{random.randint(10000, 99999)}-{random.randint(10000, 99999)}"
        
        # 生成前置文本
        prefix = self._generate_distractor_text(100)
        key_sentence = f"The passkey is {passkey}. Remember this passkey."
        
        # 生成中间干扰文本
        middle_text = self._generate_distractor_text(distance - 200)
        
        # 生成后置问题
        suffix = "What was the passkey mentioned earlier in the text?"
        
        text = prefix + " " + key_sentence + " " + middle_text + " " + suffix
        
        return {
            'text': text,
            'target': passkey
        }
    
    def _generate_bracket_task(self, distance: int) -> Dict[str, str]:
        """生成括号匹配任务"""
        # 生成嵌套括号序列
        bracket_depth = random.randint(3, 8)
        brackets = ['(', '[', '{'] * bracket_depth
        close_brackets = [')', ']', '}'] * bracket_depth
        
        # 打乱并配对
        random.shuffle(brackets)
        target_close = [close_brackets[brackets.index(b)] for b in brackets]
        
        prefix_text = self._generate_distractor_text(100)
        bracket_text = " ".join(brackets)
        middle_text = self._generate_distractor_text(distance - 200)
        question = " Complete the bracket sequence: " + bracket_text
        
        text = prefix_text + " " + bracket_text + " " + middle_text + question
        
        return {
            'text': text,
            'target': " ".join(target_close)
        }
    
    def _generate_distractor_text(self, target_length: int) -> str:
        """生成指定长度的干扰文本"""
        sentences = [
            "The weather today is quite pleasant with clear skies.",
            "Scientists have discovered new patterns in climate data.",
            "Technology continues to advance at an unprecedented rate.",
            "Educational systems worldwide are adapting to digital learning.",
            "Economic indicators suggest stable growth in emerging markets.",
            "Cultural exchanges promote understanding between nations.",
            "Environmental conservation efforts require global cooperation.",
            "Medical research leads to breakthrough treatments.",
            "Urban planning focuses on sustainable development.",
            "Agricultural innovations address food security challenges."
        ]
        
        text = ""
        while len(text) < target_length:
            text += random.choice(sentences) + " "
            
        return text[:target_length]


class WikiTextLongDataset(LongContextDataset):
    """WikiText长文本数据集"""
    
    def _load_data(self):
        """加载WikiText数据并切分为长序列"""
        # 实际实现需要根据具体数据路径调整
        data = []
        
        try:
            with open(self.data_path / f"{self.split}.txt", 'r', encoding='utf-8') as f:
                content = f.read()
                
            # 按段落分割并组合成长序列
            paragraphs = content.split('\n\n')
            current_text = ""
            
            for para in paragraphs:
                if len(current_text) + len(para) < self.max_length:
                    current_text += para + "\n\n"
                else:
                    if len(current_text) > 1000:  # 只保留足够长的序列
                        data.append({
                            'text': current_text.strip(),
                            'length': len(current_text)
                        })
                    current_text = para + "\n\n"
                    
            # 添加最后一个序列
            if len(current_text) > 1000:
                data.append({
                    'text': current_text.strip(),
                    'length': len(current_text)
                })
                
        except FileNotFoundError:
            print(f"Warning: WikiText data not found at {self.data_path}")
            # 生成模拟数据用于测试
            data = self._generate_mock_wikitext_data()
            
        return data
    
    def _generate_mock_wikitext_data(self):
        """生成模拟WikiText数据用于测试"""
        mock_articles = [
            "Machine learning is a method of data analysis that automates analytical model building.",
            "Artificial intelligence has transformed numerous industries and continues to evolve.",
            "Deep learning networks can learn complex patterns from large datasets.",
            "Natural language processing enables computers to understand human language.",
            "Computer vision allows machines to interpret and analyze visual information."
        ]
        
        data = []
        for i in range(100):  # 生成100个样本
            # 随机组合文章片段创建长文本
            num_segments = random.randint(5, 20)
            text_segments = random.choices(mock_articles, k=num_segments)
            
            # 扩展每个片段
            expanded_text = ""
            for segment in text_segments:
                expanded_text += segment + " " * 50  # 添加空格增加长度
                expanded_text += "This provides additional context and information. " * 10
                
            data.append({
                'text': expanded_text,
                'length': len(expanded_text)
            })
            
        return data


class LongBenchDataset(LongContextDataset):
    """LongBench评测数据集"""
    
    def __init__(self, 
                 data_path: str,
                 max_length: int = 32768,
                 tokenizer=None,
                 split: str = 'test',
                 task_name: str = 'narrativeqa'):
        
        self.task_name = task_name
        super().__init__(data_path, max_length, tokenizer, split)
        
    def _load_data(self):
        """加载LongBench数据"""
        data_file = self.data_path / f"{self.task_name}_{self.split}.jsonl"
        data = []
        
        try:
            with open(data_file, 'r', encoding='utf-8') as f:
                for line in f:
                    item = json.loads(line.strip())
                    data.append({
                        'context': item.get('context', ''),
                        'question': item.get('input', ''),
                        'answer': item.get('answers', [''])[0],
                        'task': self.task_name
                    })
        except FileNotFoundError:
            print(f"Warning: LongBench data not found at {data_file}")
            # 生成模拟数据
            data = self._generate_mock_longbench_data()
            
        return data
    
    def _generate_mock_longbench_data(self):
        """生成模拟LongBench数据"""
        mock_contexts = [
            "In a comprehensive study of renewable energy sources, researchers examined solar, wind, and hydroelectric power systems across multiple geographic regions. The analysis revealed significant variations in efficiency and cost-effectiveness depending on local climate conditions and infrastructure development.",
            "The historical development of transportation systems from horse-drawn carriages to modern electric vehicles represents a fascinating evolution of human ingenuity and technological advancement. Each era brought unique challenges and innovative solutions that shaped urban planning and social structures.",
            "Advances in medical technology have revolutionized diagnostic procedures and treatment protocols. From the invention of the stethoscope to modern AI-assisted imaging systems, healthcare professionals now have unprecedented capabilities for patient care and disease prevention."
        ]
        
        questions = [
            "What are the main factors affecting renewable energy efficiency?",
            "How did transportation evolution influence urban planning?",
            "What technological advances have improved medical diagnostics?"
        ]
        
        answers = [
            "Local climate conditions and infrastructure development",
            "Each era shaped urban planning through unique transportation challenges",
            "AI-assisted imaging systems and improved diagnostic procedures"
        ]
        
        data = []
        for i in range(50):  # 生成50个样本
            context_idx = i % len(mock_contexts)
            
            # 扩展上下文以创建长文本
            extended_context = mock_contexts[context_idx] + " " * 100
            extended_context += "Additional detailed information follows. " * 200
            
            data.append({
                'context': extended_context,
                'question': questions[context_idx],
                'answer': answers[context_idx],
                'task': self.task_name
            })
            
        return data


def create_text_dataloader(dataset_type: str,
                          data_path: str,
                          batch_size: int = 1,
                          max_length: int = 32768,
                          tokenizer=None,
                          split: str = 'train',
                          **kwargs) -> DataLoader:
    """创建文本数据加载器"""
    
    dataset_classes = {
        'synthetic': SyntheticLongDependencyDataset,
        'wikitext': WikiTextLongDataset,
        'longbench': LongBenchDataset
    }
    
    if dataset_type not in dataset_classes:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
    
    dataset_class = dataset_classes[dataset_type]
    
    if dataset_type == 'synthetic':
        dataset = dataset_class(
            max_length=max_length,
            tokenizer=tokenizer,
            **kwargs
        )
    else:
        dataset = dataset_class(
            data_path=data_path,
            max_length=max_length,
            tokenizer=tokenizer,
            split=split,
            **kwargs
        )
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=4,
        pin_memory=True
    )


# 导出主要类和函数
__all__ = [
    'LongContextDataset',
    'SyntheticLongDependencyDataset', 
    'WikiTextLongDataset',
    'LongBenchDataset',
    'create_text_dataloader'
]