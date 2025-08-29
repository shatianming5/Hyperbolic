"""
数据预处理工具模块

为现有数据集提供统一的预处理接口：
- 文本tokenization和长度处理（WikiText, The Pile, LongBench等）
- 图像预处理和多尺度处理（ImageNet, COCO, ADE20K等）
- 多模态数据对齐（Flickr30k, MS-COCO Captions等）
- 数据质量检查和过滤
"""

import torch
import numpy as np
from PIL import Image
from typing import List, Dict, Any, Optional, Tuple, Union
from pathlib import Path
import re
import logging
from torchvision import transforms
import warnings

# 优雅地处理可选依赖
try:
    from transformers import AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    warnings.warn("transformers not available, some features will be limited")

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    warnings.warn("opencv-python not available, some image processing features will be limited")

try:
    import jieba
    HAS_JIEBA = True
except ImportError:
    HAS_JIEBA = False


class TextPreprocessor:
    """文本预处理器 - 支持现有数据集的文本处理"""
    
    def __init__(self, 
                 tokenizer_name: str = "bert-base-uncased",
                 max_length: int = 512,
                 padding: bool = True,
                 truncation: bool = True,
                 add_special_tokens: bool = True):
        
        self.max_length = max_length
        self.padding = padding
        self.truncation = truncation
        self.add_special_tokens = add_special_tokens
        
        # 初始化tokenizer（如果可用）
        if HAS_TRANSFORMERS:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
            except Exception as e:
                logging.warning(f"Failed to load tokenizer {tokenizer_name}: {e}")
                self.tokenizer = None
        else:
            self.tokenizer = None
        
        # 初始化中文分词器（如果需要且可用）
        if HAS_JIEBA and 'chinese' in tokenizer_name.lower():
            jieba.initialize()
    
    def clean_text(self, text: str) -> str:
        """清理文本"""
        # 移除特殊字符，保留基本标点
        text = re.sub(r'[^\w\s\u4e00-\u9fff.,!?;:"\'()\-]', '', text)
        
        # 标准化空白字符
        text = re.sub(r'\s+', ' ', text).strip()
        
        # 移除过短的句子
        sentences = text.split('.')
        filtered_sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        
        return '. '.join(filtered_sentences)
    
    def tokenize(self, 
                 text: Union[str, List[str]], 
                 return_tensors: str = 'pt') -> Dict[str, torch.Tensor]:
        """文本tokenization"""
        
        if isinstance(text, str):
            text = self.clean_text(text)
        elif isinstance(text, list):
            text = [self.clean_text(t) for t in text]
        
        return self.tokenizer(
            text,
            max_length=self.max_length,
            padding=self.padding,
            truncation=self.truncation,
            add_special_tokens=self.add_special_tokens,
            return_tensors=return_tensors,
            return_attention_mask=True,
            return_token_type_ids=False
        )
    
    def create_long_context(self, 
                           texts: List[str], 
                           target_length: int,
                           separator: str = " [SEP] ") -> str:
        """创建长上下文文本"""
        combined_text = ""
        
        for text in texts:
            clean_text = self.clean_text(text)
            if len(combined_text) + len(clean_text) + len(separator) < target_length:
                combined_text += clean_text + separator
            else:
                # 截断最后一个文本片段以适应目标长度
                remaining_length = target_length - len(combined_text) - len(separator)
                if remaining_length > 50:  # 确保有意义的文本片段
                    combined_text += clean_text[:remaining_length]
                break
        
        return combined_text.strip()
    
    def chunk_text(self, 
                   text: str, 
                   chunk_size: int, 
                   overlap: int = 50) -> List[str]:
        """将长文本分块"""
        tokens = self.tokenizer.tokenize(text)
        chunks = []
        
        for i in range(0, len(tokens), chunk_size - overlap):
            chunk_tokens = tokens[i:i + chunk_size]
            chunk_text = self.tokenizer.convert_tokens_to_string(chunk_tokens)
            chunks.append(chunk_text)
            
            if i + chunk_size >= len(tokens):
                break
                
        return chunks
    
    def calculate_text_stats(self, text: str) -> Dict[str, Any]:
        """计算文本统计信息"""
        tokens = self.tokenizer.tokenize(text)
        
        return {
            'char_count': len(text),
            'token_count': len(tokens),
            'sentence_count': len(text.split('.')),
            'avg_sentence_length': len(text) / max(len(text.split('.')), 1),
            'vocabulary_size': len(set(tokens))
        }


class ImagePreprocessor:
    """图像预处理器"""
    
    def __init__(self, 
                 base_size: int = 224,
                 mean: List[float] = [0.485, 0.456, 0.406],
                 std: List[float] = [0.229, 0.224, 0.225]):
        
        self.base_size = base_size
        self.mean = mean
        self.std = std
        
    def get_transform(self, 
                     size: int = None,
                     augment: bool = False,
                     normalize: bool = True) -> transforms.Compose:
        """获取图像变换"""
        
        if size is None:
            size = self.base_size
            
        transform_list = [transforms.Resize((size, size))]
        
        if augment:
            transform_list.extend([
                transforms.RandomHorizontalFlip(0.5),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05)
            ])
            
        transform_list.append(transforms.ToTensor())
        
        if normalize:
            transform_list.append(transforms.Normalize(mean=self.mean, std=self.std))
            
        return transforms.Compose(transform_list)
    
    def create_multiscale_versions(self, 
                                 image: Image.Image, 
                                 sizes: List[int]) -> Dict[int, torch.Tensor]:
        """创建多尺度图像版本"""
        multiscale_images = {}
        
        for size in sizes:
            transform = self.get_transform(size=size, normalize=True)
            multiscale_images[size] = transform(image)
            
        return multiscale_images
    
    def apply_geometric_perturbation(self, 
                                   image: Image.Image,
                                   perturbation_type: str,
                                   strength: float) -> Image.Image:
        """应用几何扰动"""
        
        img_array = np.array(image)
        
        if perturbation_type == 'rotation':
            img_array = self._rotate_image(img_array, strength * 30)  # 最大30度
        elif perturbation_type == 'scale':
            img_array = self._scale_image(img_array, 1 + strength * 0.3)  # 最大1.3倍
        elif perturbation_type == 'translation':
            img_array = self._translate_image(img_array, strength * 0.15)  # 最大15%位移
        elif perturbation_type == 'shear':
            img_array = self._shear_image(img_array, strength * 0.2)  # 最大0.2剪切
        
        return Image.fromarray(img_array.astype(np.uint8))
    
    def _rotate_image(self, image: np.ndarray, angle: float) -> np.ndarray:
        """旋转图像"""
        if not HAS_CV2:
            # 使用PIL进行简单旋转
            pil_image = Image.fromarray(image)
            rotated_pil = pil_image.rotate(angle, fillcolor=(128, 128, 128))
            return np.array(rotated_pil)
        
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        return rotated
    
    def _scale_image(self, image: np.ndarray, scale: float) -> np.ndarray:
        """缩放图像"""
        h, w = image.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)
        
        if not HAS_CV2:
            # 使用PIL进行缩放
            pil_image = Image.fromarray(image)
            scaled_pil = pil_image.resize((new_w, new_h), Image.LANCZOS)
            scaled = np.array(scaled_pil)
        else:
            scaled = cv2.resize(image, (new_w, new_h))
        
        if scale > 1:
            # 中心裁剪
            start_h = (new_h - h) // 2
            start_w = (new_w - w) // 2
            result = scaled[start_h:start_h + h, start_w:start_w + w]
        else:
            # 中心填充
            result = np.zeros_like(image)
            start_h = (h - new_h) // 2
            start_w = (w - new_w) // 2
            result[start_h:start_h + new_h, start_w:start_w + new_w] = scaled
        
        return result
    
    def _translate_image(self, image: np.ndarray, max_shift: float) -> np.ndarray:
        """平移图像"""
        h, w = image.shape[:2]
        shift_h = int(h * max_shift * (2 * np.random.random() - 1))
        shift_w = int(w * max_shift * (2 * np.random.random() - 1))
        
        if not HAS_CV2:
            # 使用numpy进行简单平移
            result = np.zeros_like(image)
            src_h_start = max(0, -shift_h)
            src_h_end = min(h, h - shift_h)
            src_w_start = max(0, -shift_w)
            src_w_end = min(w, w - shift_w)
            
            dst_h_start = max(0, shift_h)
            dst_h_end = dst_h_start + (src_h_end - src_h_start)
            dst_w_start = max(0, shift_w)
            dst_w_end = dst_w_start + (src_w_end - src_w_start)
            
            result[dst_h_start:dst_h_end, dst_w_start:dst_w_end] = \
                image[src_h_start:src_h_end, src_w_start:src_w_end]
            return result
        else:
            M = np.float32([[1, 0, shift_w], [0, 1, shift_h]])
            translated = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            return translated
    
    def _shear_image(self, image: np.ndarray, shear_strength: float) -> np.ndarray:
        """剪切变换"""
        h, w = image.shape[:2]
        
        # 随机剪切参数
        shear_x = shear_strength * (2 * np.random.random() - 1)
        shear_y = shear_strength * (2 * np.random.random() - 1)
        
        if not HAS_CV2:
            # 没有cv2时返回原图像（避免复杂实现）
            logging.warning("Shear transformation requires opencv-python, returning original image")
            return image
        else:
            M = np.float32([[1, shear_x, 0], [shear_y, 1, 0]])
            sheared = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            return sheared
    
    def calculate_image_stats(self, image: Image.Image) -> Dict[str, Any]:
        """计算图像统计信息"""
        img_array = np.array(image)
        
        return {
            'width': image.width,
            'height': image.height,
            'channels': len(img_array.shape),
            'mean_rgb': np.mean(img_array, axis=(0, 1)).tolist(),
            'std_rgb': np.std(img_array, axis=(0, 1)).tolist(),
            'brightness': np.mean(img_array),
            'contrast': np.std(img_array)
        }


class MultimodalPreprocessor:
    """多模态预处理器"""
    
    def __init__(self, 
                 text_processor: TextPreprocessor,
                 image_processor: ImagePreprocessor):
        
        self.text_processor = text_processor
        self.image_processor = image_processor
    
    def process_image_text_pair(self, 
                              image: Image.Image,
                              text: str,
                              image_size: int = 224,
                              max_text_length: int = 512) -> Dict[str, Any]:
        """处理图像-文本对"""
        
        # 处理图像
        image_transform = self.image_processor.get_transform(size=image_size, normalize=True)
        processed_image = image_transform(image)
        
        # 处理文本
        text_tokens = self.text_processor.tokenize(text, return_tensors='pt')
        
        return {
            'image': processed_image,
            'text': text,
            'text_tokens': text_tokens,
            'image_stats': self.image_processor.calculate_image_stats(image),
            'text_stats': self.text_processor.calculate_text_stats(text)
        }
    
    def create_long_multimodal_sequence(self,
                                      images: List[Image.Image],
                                      texts: List[str],
                                      max_sequence_length: int = 8,
                                      image_size: int = 224) -> Dict[str, Any]:
        """创建长多模态序列"""
        
        # 限制序列长度
        num_items = min(len(images), len(texts), max_sequence_length)
        selected_images = images[:num_items]
        selected_texts = texts[:num_items]
        
        # 处理图像序列
        processed_images = []
        for img in selected_images:
            img_transform = self.image_processor.get_transform(size=image_size, normalize=True)
            processed_images.append(img_transform(img))
        
        # 组合文本
        combined_text = self.text_processor.create_long_context(
            selected_texts, 
            target_length=2048,  # 较长的上下文
            separator=" [IMAGE] "
        )
        
        # tokenize组合文本
        text_tokens = self.text_processor.tokenize(combined_text, return_tensors='pt')
        
        # 创建attention mask
        image_mask = torch.ones(len(processed_images))
        if len(processed_images) < max_sequence_length:
            # padding
            padding_images = torch.zeros(
                max_sequence_length - len(processed_images),
                *processed_images[0].shape
            )
            processed_images.extend([padding_images[i] for i in range(padding_images.shape[0])])
            
            image_padding_mask = torch.zeros(max_sequence_length - len(selected_images))
            image_mask = torch.cat([image_mask, image_padding_mask])
        
        return {
            'images': torch.stack(processed_images),
            'image_mask': image_mask,
            'text': combined_text,
            'text_tokens': text_tokens,
            'sequence_length': num_items
        }


class DataQualityChecker:
    """数据质量检查器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def check_text_quality(self, text: str) -> Dict[str, Any]:
        """检查文本质量"""
        issues = []
        
        # 长度检查
        if len(text) < 10:
            issues.append("Text too short")
        elif len(text) > 100000:
            issues.append("Text too long")
        
        # 字符检查
        if len(re.findall(r'[^\w\s\u4e00-\u9fff]', text)) / len(text) > 0.3:
            issues.append("Too many special characters")
        
        # 重复检查
        words = text.split()
        if len(words) > 0 and len(set(words)) / len(words) < 0.3:
            issues.append("High word repetition")
        
        # 语言一致性检查
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
        english_chars = len(re.findall(r'[a-zA-Z]', text))
        
        if chinese_chars > 0 and english_chars > 0:
            if min(chinese_chars, english_chars) / max(chinese_chars, english_chars) > 0.3:
                issues.append("Mixed language content")
        
        return {
            'is_valid': len(issues) == 0,
            'issues': issues,
            'quality_score': max(0, 1 - len(issues) * 0.2)
        }
    
    def check_image_quality(self, image: Image.Image) -> Dict[str, Any]:
        """检查图像质量"""
        issues = []
        
        img_array = np.array(image)
        
        # 尺寸检查
        if min(image.width, image.height) < 32:
            issues.append("Image too small")
        elif max(image.width, image.height) > 4096:
            issues.append("Image too large")
        
        # 亮度检查
        brightness = np.mean(img_array)
        if brightness < 20:
            issues.append("Image too dark")
        elif brightness > 235:
            issues.append("Image too bright")
        
        # 对比度检查
        contrast = np.std(img_array)
        if contrast < 10:
            issues.append("Low contrast")
        
        # 颜色通道检查
        if len(img_array.shape) == 3:
            channel_means = np.mean(img_array, axis=(0, 1))
            if np.std(channel_means) < 5:
                issues.append("Poor color diversity")
        
        return {
            'is_valid': len(issues) == 0,
            'issues': issues,
            'quality_score': max(0, 1 - len(issues) * 0.2),
            'brightness': float(brightness),
            'contrast': float(contrast)
        }
    
    def filter_dataset(self, 
                      dataset: List[Dict[str, Any]], 
                      min_quality_score: float = 0.6) -> List[Dict[str, Any]]:
        """过滤数据集"""
        
        filtered_data = []
        
        for item in dataset:
            is_valid = True
            
            # 检查文本质量（如果存在）
            if 'text' in item or 'caption' in item:
                text = item.get('text', item.get('caption', ''))
                text_quality = self.check_text_quality(text)
                if text_quality['quality_score'] < min_quality_score:
                    is_valid = False
            
            # 检查图像质量（如果存在）
            if 'image' in item:
                image_quality = self.check_image_quality(item['image'])
                if image_quality['quality_score'] < min_quality_score:
                    is_valid = False
            
            if is_valid:
                filtered_data.append(item)
        
        self.logger.info(f"Filtered dataset: {len(filtered_data)}/{len(dataset)} items passed quality check")
        
        return filtered_data


# 导出主要类
__all__ = [
    'TextPreprocessor',
    'ImagePreprocessor', 
    'MultimodalPreprocessor',
    'DataQualityChecker'
]