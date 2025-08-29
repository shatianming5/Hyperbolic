#!/usr/bin/env python3
"""
数据集下载脚本

为H2-RoPE研究项目下载和准备所需的数据集：
- 文本数据集：WikiText-103, The Pile, LongBench
- 视觉数据集：ImageNet-1K, COCO, ADE20K  
- 多模态数据集：Flickr30k, MS-COCO Captions

使用方法:
    python scripts/data_download.py --data_dir /path/to/data
"""

import os
import sys
import argparse
import logging
import requests
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse
from tqdm import tqdm
import json

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

class DataDownloader:
    """数据集下载器"""
    
    def __init__(self, data_dir: str, force_redownload: bool = False):
        self.data_dir = Path(data_dir)
        self.force_redownload = force_redownload
        self.logger = self._setup_logger()
        
        # 创建数据目录
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # 数据集配置
        self.dataset_configs = self._get_dataset_configs()
    
    def _setup_logger(self) -> logging.Logger:
        """设置日志"""
        logger = logging.getLogger('DataDownloader')
        logger.setLevel(logging.INFO)
        
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        
        return logger
    
    def _get_dataset_configs(self) -> Dict:
        """获取数据集配置"""
        return {
            # 文本数据集
            'wikitext': {
                'type': 'text',
                'urls': {
                    'train_part1': 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-v1/train-00000-of-00002.parquet?download=true',
                    'train_part2': 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-v1/train-00001-of-00002.parquet?download=true',
                    'test': 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-v1/test-00000-of-00001.parquet?download=true',
                    'validation': 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-v1/validation-00000-of-00001.parquet?download=true'
                },
                'final_dir': 'text/wikitext-103',
                'size': '~315MB',
                'description': 'WikiText-103 长文本语言建模数据集 (来自Hugging Face)'
            },
            
            'pile': {
                'type': 'text', 
                'urls': {
                    'test': 'https://huggingface.co/datasets/monology/pile-uncopyrighted/resolve/main/test.jsonl.zst?download=true',
                    'validation': 'https://huggingface.co/datasets/monology/pile-uncopyrighted/resolve/main/val.jsonl.zst?download=true',
                    'train_00': 'https://huggingface.co/datasets/monology/pile-uncopyrighted/resolve/main/train/00.jsonl.zst?download=true',
                    'train_01': 'https://huggingface.co/datasets/monology/pile-uncopyrighted/resolve/main/train/01.jsonl.zst?download=true',
                    'train_02': 'https://huggingface.co/datasets/monology/pile-uncopyrighted/resolve/main/train/02.jsonl.zst?download=true'
                },
                'final_dir': 'text/pile',
                'size': '~34GB (test/val + 3 train files)',
                'description': 'The Pile 大规模文本数据集 (无版权问题版本, 包含部分训练集)',
                'note': '完整训练集(30个文件)需要从 https://huggingface.co/datasets/monology/pile-uncopyrighted/tree/main/train 下载更多文件'
            },
            
            'longbench': {
                'type': 'text',
                'url': 'https://github.com/THUDM/LongBench/archive/refs/heads/main.zip',
                'filename': 'longbench-main.zip', 
                'final_dir': 'text/longbench',
                'size': '~50MB',
                'description': 'LongBench 长上下文评测基准'
            },
            
            # 视觉数据集
            'imagenet': {
                'type': 'vision',
                'url': 'manual',  # 需要手动下载
                'final_dir': 'vision/imagenet',
                'size': '~150GB',
                'description': 'ImageNet-1K 图像分类数据集',
                'note': '需要从官网 https://image-net.org/ 申请下载'
            },
            
            'coco': {
                'type': 'vision',
                'urls': {
                    'train_images': 'http://images.cocodataset.org/zips/train2017.zip',
                    'val_images': 'http://images.cocodataset.org/zips/val2017.zip',
                    'annotations': 'http://images.cocodataset.org/annotations/annotations_trainval2017.zip'
                },
                'final_dir': 'vision/coco',
                'size': '~25GB',
                'description': 'COCO 2017 目标检测数据集'
            },
            
            'ade20k': {
                'type': 'vision',
                'url': 'https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip',
                'filename': 'ADEChallengeData2016.zip',
                'final_dir': 'vision/ade20k',
                'size': '~1GB',
                'description': 'ADE20K 语义分割数据集'
            },
            
            # 多模态数据集
            'flickr30k': {
                'type': 'multimodal',
                'urls': {
                    'images': 'https://huggingface.co/datasets/nlphuji/flickr30k/resolve/main/flickr30k-images.zip?download=true',
                    'annotations': 'https://huggingface.co/datasets/nlphuji/flickr30k/resolve/main/flickr_annotations_30k.csv?download=true'
                },
                'final_dir': 'multimodal/flickr30k',
                'size': '~4.4GB',
                'description': 'Flickr30K 图文匹配数据集 (来自Hugging Face)'
            },
            
            'mscoco_captions': {
                'type': 'multimodal',
                'urls': {
                    'train_images': 'http://images.cocodataset.org/zips/train2017.zip',
                    'val_images': 'http://images.cocodataset.org/zips/val2017.zip', 
                    'captions': 'http://images.cocodataset.org/annotations/annotations_trainval2017.zip'
                },
                'final_dir': 'multimodal/mscoco_captions',
                'size': '~25GB',
                'description': 'MS-COCO Captions 图文描述数据集'
            }
        }
    
    def download_file(self, url: str, filepath: Path, desc: str = None) -> bool:
        """下载文件"""
        if filepath.exists() and not self.force_redownload:
            self.logger.info(f"文件已存在，跳过下载: {filepath}")
            return True
        
        try:
            self.logger.info(f"开始下载: {url}")
            
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(filepath, 'wb') as f:
                with tqdm(
                    desc=desc or f"下载 {filepath.name}",
                    total=total_size,
                    unit='B',
                    unit_scale=True
                ) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            
            self.logger.info(f"下载完成: {filepath}")
            return True
            
        except Exception as e:
            self.logger.error(f"下载失败 {url}: {e}")
            if filepath.exists():
                filepath.unlink()
            return False
    
    
    def download_wikitext(self) -> bool:
        """下载WikiText-103数据集"""
        config = self.dataset_configs['wikitext']
        
        # 创建目录
        final_dir = self.data_dir / config['final_dir']
        final_dir.mkdir(parents=True, exist_ok=True)
        
        success = True
        
        # 下载多个parquet文件
        for name, url in config['urls'].items():
            filename = f"wikitext-103-{name}.parquet"
            file_path = final_dir / filename
            
            if not self.download_file(url, file_path, f"WikiText-103 {name}"):
                success = False
                continue
        
        if success:
            self.logger.info("WikiText-103 下载完成")
        
        return success
    
    def download_pile_sample(self) -> bool:
        """下载The Pile数据集样本"""
        config = self.dataset_configs['pile']
        
        final_dir = self.data_dir / config['final_dir']
        final_dir.mkdir(parents=True, exist_ok=True)
        
        success = True
        
        # 下载test和validation文件
        for name, url in config['urls'].items():
            filename = f"pile-{name}.jsonl.zst"
            file_path = final_dir / filename
            
            if not self.download_file(url, file_path, f"The Pile {name}"):
                success = False
                continue
        
        # 创建说明文件
        if success:
            readme_content = """# The Pile 数据集

已下载的文件:
- pile-test.jsonl.zst (338MB)
- pile-validation.jsonl.zst (338MB)
- pile-train_00.jsonl.zst (11.1GB)
- pile-train_01.jsonl.zst (11.1GB)
- pile-train_02.jsonl.zst (11.1GB)

## 完整训练集下载
如需完整训练集(30个文件，330GB)，请使用以下方法：

### 方法1: Hugging Face datasets库 (推荐)
```python
from datasets import load_dataset
dataset = load_dataset("monology/pile-uncopyrighted", streaming=True)
```

### 方法2: 手动下载剩余训练文件
访问 https://huggingface.co/datasets/monology/pile-uncopyrighted/tree/main/train
下载剩余27个训练文件 (03.jsonl.zst 到 29.jsonl.zst)

## 数据集信息
- **版本**: pile-uncopyrighted (无版权问题版本)
- **格式**: JSON Lines, Zstandard压缩
- **许可**: 其他许可证 (详见Hugging Face页面)
- **当前下载**: 5个文件，约34GB
- **完整数据集**: 32个文件，约363GB
"""
            
            with open(final_dir / 'README.md', 'w', encoding='utf-8') as f:
                f.write(readme_content)
        
        if success:
            self.logger.info("The Pile 数据集下载完成")
        
        return success
    
    def download_longbench(self) -> bool:
        """下载LongBench数据集"""
        config = self.dataset_configs['longbench']
        
        final_dir = self.data_dir / config['final_dir']
        final_dir.mkdir(parents=True, exist_ok=True)
        
        # 下载文件到最终目录
        archive_path = final_dir / config['filename']
        if not self.download_file(config['url'], archive_path, "LongBench"):
            return False
        
        self.logger.info("LongBench 下载完成")
        return True
    
    def download_coco(self) -> bool:
        """下载COCO数据集"""
        config = self.dataset_configs['coco']
        
        final_dir = self.data_dir / config['final_dir']
        final_dir.mkdir(parents=True, exist_ok=True)
        
        success = True
        
        for name, url in config['urls'].items():
            filename = Path(urlparse(url).path).name
            archive_path = final_dir / filename
            
            # 下载文件到最终目录
            if not self.download_file(url, archive_path, f"COCO {name}"):
                success = False
                continue
        
        if success:
            self.logger.info("COCO 数据集下载完成")
        
        return success
    
    def download_ade20k(self) -> bool:
        """下载ADE20K数据集"""
        config = self.dataset_configs['ade20k']
        
        final_dir = self.data_dir / config['final_dir']
        final_dir.mkdir(parents=True, exist_ok=True)
        
        # 下载文件到最终目录
        archive_path = final_dir / config['filename']
        if not self.download_file(config['url'], archive_path, "ADE20K"):
            return False
        
        self.logger.info("ADE20K 下载完成")
        return True
    
    def download_flickr30k(self) -> bool:
        """下载Flickr30K数据集"""
        config = self.dataset_configs['flickr30k']
        
        final_dir = self.data_dir / config['final_dir']
        final_dir.mkdir(parents=True, exist_ok=True)
        
        success = True
        
        # 下载图像和标注文件
        for name, url in config['urls'].items():
            if name == 'images':
                filename = 'flickr30k-images.zip'
            elif name == 'annotations':
                filename = 'flickr_annotations_30k.csv'
            else:
                filename = f'flickr30k-{name}'
                
            file_path = final_dir / filename
            
            if not self.download_file(url, file_path, f"Flickr30K {name}"):
                success = False
                continue
        
        if success:
            self.logger.info("Flickr30K 下载完成")
        
        return success
    
    def create_manual_download_instructions(self, dataset: str):
        """创建手动下载说明"""
        config = self.dataset_configs[dataset]
        final_dir = self.data_dir / config['final_dir']
        final_dir.mkdir(parents=True, exist_ok=True)
        
        if dataset == 'imagenet':
            instructions = """
# ImageNet-1K 数据集手动下载说明

ImageNet数据集需要手动申请下载：

1. 访问 https://image-net.org/
2. 注册账号并同意使用条款
3. 下载以下文件：
   - ILSVRC2012_img_train.tar (~138GB)
   - ILSVRC2012_img_val.tar (~6.3GB)
   - ILSVRC2012_devkit_t12.tar.gz (~2.5MB)

4. 将下载的文件放在此目录下：
   {}

5. 如需解压，可手动处理：
   ```bash
   # 解压到相应目录（可选）
   tar -xvf ILSVRC2012_img_train.tar
   tar -xvf ILSVRC2012_img_val.tar  
   tar -xvf ILSVRC2012_devkit_t12.tar.gz
   ```

数据集大小: ~150GB
""".format(final_dir)
        
        with open(final_dir / 'DOWNLOAD_INSTRUCTIONS.md', 'w', encoding='utf-8') as f:
            f.write(instructions)
        
        self.logger.info(f"{dataset} 手动下载说明已创建")
    
    def download_dataset(self, dataset: str) -> bool:
        """下载指定数据集"""
        if dataset not in self.dataset_configs:
            self.logger.error(f"未知数据集: {dataset}")
            return False
        
        config = self.dataset_configs[dataset]
        self.logger.info(f"开始下载数据集: {dataset}")
        self.logger.info(f"描述: {config['description']}")
        self.logger.info(f"大小: {config.get('size', 'Unknown')}")
        
        # 检查是否需要手动下载
        if config.get('url') == 'manual':
            self.create_manual_download_instructions(dataset)
            return True
        
        # 调用对应的下载函数
        download_methods = {
            'wikitext': self.download_wikitext,
            'pile': self.download_pile_sample,
            'longbench': self.download_longbench,
            'coco': self.download_coco,
            'ade20k': self.download_ade20k,
            'flickr30k': self.download_flickr30k,
            'mscoco_captions': self.download_coco,  # 使用相同的COCO下载
            'imagenet': lambda: self.create_manual_download_instructions('imagenet')
        }
        
        if dataset in download_methods:
            return download_methods[dataset]()
        else:
            self.logger.error(f"未实现的下载方法: {dataset}")
            return False
    
    def download_all(self, dataset_types: Optional[List[str]] = None) -> Dict[str, bool]:
        """下载所有数据集"""
        if dataset_types is None:
            dataset_types = ['text', 'vision', 'multimodal']
        
        results = {}
        
        for dataset, config in self.dataset_configs.items():
            if config['type'] in dataset_types:
                results[dataset] = self.download_dataset(dataset)
        
        return results
    
    def list_datasets(self):
        """列出所有可用数据集"""
        print("\n=== 可下载的数据集 ===\n")
        
        for dtype in ['text', 'vision', 'multimodal']:
            print(f"{dtype.upper()} 数据集:")
            for name, config in self.dataset_configs.items():
                if config['type'] == dtype:
                    size = config.get('size', 'Unknown')
                    desc = config['description']
                    note = config.get('note', '')
                    
                    print(f"  • {name:15} | {size:10} | {desc}")
                    if note:
                        print(f"    说明: {note}")
            print()
    
    def create_data_summary(self):
        """创建数据集摘要文件"""
        summary = {
            'downloaded_at': str(Path.cwd()),
            'datasets': {},
            'total_size_estimate': '~200GB',
            'notes': [
                '某些数据集需要手动下载',
                '建议使用SSD存储以提高I/O性能',
                '确保有足够的磁盘空间'
            ]
        }
        
        for name, config in self.dataset_configs.items():
            final_dir = self.data_dir / config['final_dir']
            
            summary['datasets'][name] = {
                'type': config['type'],
                'description': config['description'],
                'size': config.get('size', 'Unknown'),
                'path': str(final_dir),
                'downloaded': final_dir.exists() and any(final_dir.iterdir()),
                'manual_download': config.get('url') == 'manual'
            }
        
        summary_file = self.data_dir / 'dataset_summary.json'
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"数据集摘要保存至: {summary_file}")


def main():
    parser = argparse.ArgumentParser(
        description="H2-RoPE研究项目数据集下载工具 - 自动下载所有数据集",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 下载所有数据集到默认目录
  python scripts/data_download.py
  
  # 下载所有数据集到指定目录
  python scripts/data_download.py --data_dir /data
  
  # 强制重新下载所有数据集
  python scripts/data_download.py --data_dir /data --force
        """
    )
    
    parser.add_argument(
        '--data_dir',
        type=str,
        default='./data',
        help='数据存储目录 (默认: ./data)'
    )
    
    parser.add_argument(
        '--force',
        action='store_true',
        help='强制重新下载已存在的文件'
    )
    
    args = parser.parse_args()
    
    print("开始下载H2-RoPE项目所需的所有数据集...")
    print(f"数据存储位置: {args.data_dir}")
    print()
    
    # 创建下载器
    downloader = DataDownloader(args.data_dir, args.force)
    
    # 显示即将下载的数据集信息
    downloader.list_datasets()
    
    # 下载所有数据集
    results = downloader.download_all()
    
    # 打印结果摘要
    print("\n=== 下载结果 ===")
    for dataset, success in results.items():
        status = "✓ 成功" if success else "✗ 失败"
        print(f"{dataset:15} | {status}")
    
    # 创建摘要文件
    downloader.create_data_summary()
    
    print(f"\n数据存储位置: {downloader.data_dir}")
    print("下载完成！")


if __name__ == '__main__':
    main()