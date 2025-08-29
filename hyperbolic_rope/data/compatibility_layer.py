"""
向后兼容性保证层
确保现有代码可以无缝使用新的UnifiedBatch系统，同时提供平滑的迁移路径
"""

import torch
from torch.utils.data import DataLoader
from typing import Dict, Any, List, Optional, Union, Iterator, Callable
import warnings
import logging
from functools import wraps
from contextlib import contextmanager

from .unified_batch import UnifiedBatch, DataModality
from .unified_data_factory import UnifiedDataFactory
from .data_factory import DataFactory  # 原有DataFactory
from ..train.unified_trainer import UniversalTrainer
from ..train.base_trainer import BaseTrainer


class CompatibilityMode:
    """兼容性模式配置"""
    STRICT = "strict"           # 严格模式：任何不兼容都报错
    WARNING = "warning"         # 警告模式：不兼容时警告但继续
    SILENT = "silent"           # 静默模式：自动适配，不显示警告
    MIGRATION = "migration"     # 迁移模式：提供迁移建议


class MigrationTracker:
    """迁移跟踪器"""
    
    def __init__(self):
        self.compatibility_issues = []
        self.migration_suggestions = []
        self.usage_patterns = {}
        
    def record_issue(self, issue_type: str, description: str, suggestion: str = ""):
        """记录兼容性问题"""
        self.compatibility_issues.append({
            'type': issue_type,
            'description': description,
            'suggestion': suggestion
        })
        
    def record_usage(self, api_name: str, usage_count: int = 1):
        """记录API使用情况"""
        if api_name in self.usage_patterns:
            self.usage_patterns[api_name] += usage_count
        else:
            self.usage_patterns[api_name] = usage_count
    
    def get_migration_report(self) -> Dict[str, Any]:
        """获取迁移报告"""
        return {
            'total_issues': len(self.compatibility_issues),
            'issues_by_type': self._group_issues_by_type(),
            'top_used_apis': self._get_top_used_apis(),
            'migration_priority': self._calculate_migration_priority(),
            'detailed_issues': self.compatibility_issues
        }
    
    def _group_issues_by_type(self) -> Dict[str, int]:
        """按类型分组问题"""
        groups = {}
        for issue in self.compatibility_issues:
            issue_type = issue['type']
            groups[issue_type] = groups.get(issue_type, 0) + 1
        return groups
    
    def _get_top_used_apis(self) -> List[tuple]:
        """获取最常用的API"""
        return sorted(self.usage_patterns.items(), key=lambda x: x[1], reverse=True)[:10]
    
    def _calculate_migration_priority(self) -> str:
        """计算迁移优先级"""
        total_issues = len(self.compatibility_issues)
        if total_issues == 0:
            return "low"
        elif total_issues < 5:
            return "medium"
        else:
            return "high"


class CompatibilityLayer:
    """
    兼容性层主类
    提供自动检测、适配和迁移功能
    """
    
    def __init__(self, mode: str = CompatibilityMode.WARNING):
        self.mode = mode
        self.logger = logging.getLogger(__name__)
        self.tracker = MigrationTracker()
        
        # 全局兼容性开关
        self.global_compatibility_enabled = True
        
        # API重定向映射
        self.api_redirects = {}
        
    @contextmanager
    def compatibility_context(self, mode: Optional[str] = None):
        """兼容性上下文管理器"""
        old_mode = self.mode
        if mode:
            self.mode = mode
        
        try:
            yield self
        finally:
            self.mode = old_mode
    
    def enable_automatic_migration(self):
        """启用自动迁移"""
        self.global_compatibility_enabled = True
        self.logger.info("已启用自动迁移功能")
    
    def disable_automatic_migration(self):
        """禁用自动迁移"""
        self.global_compatibility_enabled = False
        self.logger.info("已禁用自动迁移功能")
    
    def register_api_redirect(self, old_api: str, new_api: Callable):
        """注册API重定向"""
        self.api_redirects[old_api] = new_api
    
    def adapt_batch_data(self, 
                        batch_data: Any, 
                        context: str = "unknown") -> UnifiedBatch:
        """
        适配批数据到UnifiedBatch格式
        
        Args:
            batch_data: 原始批数据
            context: 调用上下文
            
        Returns:
            UnifiedBatch格式的数据
        """
        self.tracker.record_usage('adapt_batch_data')
        
        # 如果已经是UnifiedBatch，直接返回
        if isinstance(batch_data, UnifiedBatch):
            return batch_data
        
        try:
            # 推断模态和数据集名称
            modality = self._infer_modality_from_batch(batch_data)
            dataset_name = self._infer_dataset_name(context, batch_data)
            
            # 转换
            unified_batch = UnifiedBatch.from_legacy_batch(
                batch_data, modality, dataset_name
            )
            
            if self.mode == CompatibilityMode.WARNING:
                self.logger.warning(
                    f"自动转换批数据到UnifiedBatch格式 (context: {context})"
                )
            elif self.mode == CompatibilityMode.MIGRATION:
                self.tracker.record_issue(
                    'batch_format',
                    f'在{context}中使用了legacy批格式',
                    '建议直接使用UnifiedBatch格式或UnifiedDataFactory'
                )
            
            return unified_batch
            
        except Exception as e:
            if self.mode == CompatibilityMode.STRICT:
                raise RuntimeError(f"无法适配批数据: {e}")
            else:
                self.logger.error(f"批数据适配失败: {e}")
                self.tracker.record_issue(
                    'adaptation_failure',
                    f'批数据适配失败: {e}',
                    '检查数据格式或使用原生UnifiedBatch'
                )
                raise
    
    def adapt_dataloader(self, 
                        dataloader: DataLoader,
                        dataset_type: str = "auto") -> Iterator[UnifiedBatch]:
        """
        适配DataLoader到UnifiedBatch迭代器
        
        Args:
            dataloader: 原始DataLoader
            dataset_type: 数据集类型
            
        Returns:
            UnifiedBatch迭代器
        """
        self.tracker.record_usage('adapt_dataloader')
        
        if dataset_type == "auto":
            dataset_type = self._infer_dataset_type_from_dataloader(dataloader)
        
        def adapted_iterator():
            for batch in dataloader:
                try:
                    unified_batch = self.adapt_batch_data(batch, f"dataloader_{dataset_type}")
                    yield unified_batch
                except Exception as e:
                    if self.mode == CompatibilityMode.STRICT:
                        raise
                    else:
                        self.logger.error(f"跳过有问题的批次: {e}")
                        continue
        
        if self.mode == CompatibilityMode.WARNING:
            self.logger.warning(
                f"适配DataLoader到UnifiedBatch迭代器 (类型: {dataset_type})"
            )
        elif self.mode == CompatibilityMode.MIGRATION:
            self.tracker.record_issue(
                'dataloader_adaptation',
                f'使用了legacy DataLoader适配',
                '建议使用UnifiedDataFactory.create_unified_dataloader()'
            )
        
        return adapted_iterator()
    
    def adapt_data_factory(self, 
                          legacy_factory: DataFactory) -> UnifiedDataFactory:
        """
        适配DataFactory到UnifiedDataFactory
        
        Args:
            legacy_factory: 原始DataFactory
            
        Returns:
            UnifiedDataFactory实例
        """
        self.tracker.record_usage('adapt_data_factory')
        
        try:
            unified_factory = UnifiedDataFactory(
                legacy_factory.config, 
                legacy_factory
            )
            
            if self.mode == CompatibilityMode.WARNING:
                self.logger.warning("适配DataFactory到UnifiedDataFactory")
            elif self.mode == CompatibilityMode.MIGRATION:
                self.tracker.record_issue(
                    'data_factory_adaptation',
                    '使用了legacy DataFactory适配',
                    '建议直接使用UnifiedDataFactory'
                )
            
            return unified_factory
            
        except Exception as e:
            if self.mode == CompatibilityMode.STRICT:
                raise RuntimeError(f"DataFactory适配失败: {e}")
            else:
                self.logger.error(f"DataFactory适配失败: {e}")
                self.tracker.record_issue(
                    'factory_adaptation_failure',
                    f'DataFactory适配失败: {e}',
                    '检查DataFactory配置或手动迁移'
                )
                raise
    
    def adapt_trainer(self, 
                     legacy_trainer: BaseTrainer) -> UniversalTrainer:
        """
        适配BaseTrainer到UniversalTrainer
        
        Args:
            legacy_trainer: 原始训练器
            
        Returns:
            UniversalTrainer实例
        """
        self.tracker.record_usage('adapt_trainer')
        
        try:
            # 适配数据工厂
            unified_data_factory = self.adapt_data_factory(legacy_trainer.data_factory)
            
            # 创建UniversalTrainer
            universal_trainer = UniversalTrainer(
                legacy_trainer.config,
                legacy_trainer.model,
                unified_data_factory,
                legacy_trainer.device
            )
            
            # 复制训练状态
            universal_trainer.global_step = getattr(legacy_trainer, 'global_step', 0)
            universal_trainer.optimizer = getattr(legacy_trainer, 'optimizer', None)
            universal_trainer.scheduler = getattr(legacy_trainer, 'scheduler', None)
            universal_trainer.scaler = getattr(legacy_trainer, 'scaler', None)
            
            if self.mode == CompatibilityMode.WARNING:
                self.logger.warning("适配BaseTrainer到UniversalTrainer")
            elif self.mode == CompatibilityMode.MIGRATION:
                self.tracker.record_issue(
                    'trainer_adaptation',
                    '使用了legacy BaseTrainer适配',
                    '建议直接使用UniversalTrainer'
                )
            
            return universal_trainer
            
        except Exception as e:
            if self.mode == CompatibilityMode.STRICT:
                raise RuntimeError(f"训练器适配失败: {e}")
            else:
                self.logger.error(f"训练器适配失败: {e}")
                self.tracker.record_issue(
                    'trainer_adaptation_failure',
                    f'训练器适配失败: {e}',
                    '检查训练器配置或手动迁移'
                )
                raise
    
    def _infer_modality_from_batch(self, batch_data: Any) -> str:
        """从批数据推断模态"""
        if isinstance(batch_data, dict):
            has_text = any(key in batch_data for key in ['input_ids', 'text'])
            has_vision = any(key in batch_data for key in ['pixel_values', 'image', 'images'])
            
            if has_text and has_vision:
                return DataModality.MULTIMODAL.value
            elif has_vision:
                return DataModality.VISION.value
            elif has_text:
                return DataModality.TEXT.value
        
        return DataModality.TEXT.value  # 默认
    
    def _infer_dataset_name(self, context: str, batch_data: Any) -> str:
        """推断数据集名称"""
        # 尝试从context中提取信息
        if 'dataloader' in context:
            return context.replace('dataloader_', '') + '_data'
        
        # 尝试从batch_data中提取信息
        if isinstance(batch_data, dict) and 'dataset_name' in batch_data:
            return batch_data['dataset_name']
        
        return 'legacy_data'
    
    def _infer_dataset_type_from_dataloader(self, dataloader: DataLoader) -> str:
        """从DataLoader推断数据集类型"""
        # 尝试从数据集类名推断
        if hasattr(dataloader, 'dataset'):
            dataset_class_name = dataloader.dataset.__class__.__name__.lower()
            
            if 'text' in dataset_class_name or 'nlp' in dataset_class_name:
                return 'text'
            elif 'image' in dataset_class_name or 'vision' in dataset_class_name:
                return 'vision'
            elif 'multimodal' in dataset_class_name:
                return 'multimodal'
        
        return 'text'  # 默认


# 全局兼容性层实例
_global_compatibility_layer = None


def get_compatibility_layer() -> CompatibilityLayer:
    """获取全局兼容性层"""
    global _global_compatibility_layer
    if _global_compatibility_layer is None:
        _global_compatibility_layer = CompatibilityLayer()
    return _global_compatibility_layer


def set_compatibility_mode(mode: str):
    """设置全局兼容性模式"""
    layer = get_compatibility_layer()
    layer.mode = mode


# === 装饰器：自动兼容性适配 ===

def auto_adapt_batch(func):
    """装饰器：自动适配批数据参数"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        layer = get_compatibility_layer()
        
        # 查找batch参数
        new_args = []
        for arg in args:
            if isinstance(arg, dict) and not isinstance(arg, UnifiedBatch):
                # 可能是batch数据
                try:
                    adapted_batch = layer.adapt_batch_data(arg, func.__name__)
                    new_args.append(adapted_batch)
                except:
                    new_args.append(arg)
            else:
                new_args.append(arg)
        
        # 查找kwargs中的batch
        new_kwargs = {}
        for key, value in kwargs.items():
            if key == 'batch' and isinstance(value, dict) and not isinstance(value, UnifiedBatch):
                try:
                    adapted_batch = layer.adapt_batch_data(value, func.__name__)
                    new_kwargs[key] = adapted_batch
                except:
                    new_kwargs[key] = value
            else:
                new_kwargs[key] = value
        
        return func(*new_args, **new_kwargs)
    
    return wrapper


def auto_adapt_dataloader(func):
    """装饰器：自动适配DataLoader参数"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        layer = get_compatibility_layer()
        
        # 查找DataLoader参数并适配
        new_args = []
        for arg in args:
            if isinstance(arg, DataLoader):
                try:
                    adapted_iterator = layer.adapt_dataloader(arg)
                    new_args.append(adapted_iterator)
                except:
                    new_args.append(arg)
            else:
                new_args.append(arg)
        
        new_kwargs = {}
        for key, value in kwargs.items():
            if isinstance(value, DataLoader) and 'dataloader' in key.lower():
                try:
                    adapted_iterator = layer.adapt_dataloader(value)
                    new_kwargs[key] = adapted_iterator
                except:
                    new_kwargs[key] = value
            else:
                new_kwargs[key] = value
        
        return func(*new_args, **new_kwargs)
    
    return wrapper


# === 便捷函数：快速兼容性检查 ===

def check_compatibility(obj: Any) -> Dict[str, Any]:
    """
    检查对象的兼容性
    
    Args:
        obj: 要检查的对象
        
    Returns:
        兼容性报告
    """
    report = {
        'compatible': True,
        'object_type': type(obj).__name__,
        'issues': [],
        'suggestions': []
    }
    
    if isinstance(obj, DataFactory):
        report['issues'].append('使用了legacy DataFactory')
        report['suggestions'].append('迁移到UnifiedDataFactory')
        report['compatible'] = False
        
    elif isinstance(obj, BaseTrainer) and not isinstance(obj, UniversalTrainer):
        report['issues'].append('使用了legacy BaseTrainer')
        report['suggestions'].append('迁移到UniversalTrainer')
        report['compatible'] = False
        
    elif isinstance(obj, DataLoader):
        report['issues'].append('使用了原始DataLoader')
        report['suggestions'].append('使用UnifiedDataFactory创建数据迭代器')
        report['compatible'] = False
        
    elif isinstance(obj, dict) and not isinstance(obj, UnifiedBatch):
        # 检查是否可能是batch数据
        if any(key in obj for key in ['input_ids', 'pixel_values', 'text', 'image']):
            report['issues'].append('使用了legacy批数据格式')
            report['suggestions'].append('转换到UnifiedBatch格式')
            report['compatible'] = False
    
    return report


def get_migration_suggestions() -> List[str]:
    """获取迁移建议"""
    layer = get_compatibility_layer()
    report = layer.tracker.get_migration_report()
    
    suggestions = []
    
    # 基于问题类型生成建议
    for issue_type, count in report['issues_by_type'].items():
        if issue_type == 'batch_format':
            suggestions.append(
                f"发现{count}个批格式问题，建议使用UnifiedBatch.from_legacy_batch()转换"
            )
        elif issue_type == 'dataloader_adaptation':
            suggestions.append(
                f"发现{count}个DataLoader适配问题，建议使用UnifiedDataFactory"
            )
        elif issue_type == 'trainer_adaptation':
            suggestions.append(
                f"发现{count}个训练器适配问题，建议迁移到UniversalTrainer"
            )
    
    # 基于使用频率生成建议
    if report['top_used_apis']:
        most_used_api, usage_count = report['top_used_apis'][0]
        if usage_count > 10:
            suggestions.append(
                f"API '{most_used_api}' 使用频率高({usage_count}次)，建议优先迁移"
            )
    
    return suggestions


# === 兼容性测试工具 ===

def test_batch_compatibility(batch_data: Any) -> bool:
    """测试批数据兼容性"""
    try:
        layer = get_compatibility_layer()
        with layer.compatibility_context(CompatibilityMode.STRICT):
            unified_batch = layer.adapt_batch_data(batch_data, "test")
            validation_issues = unified_batch.validate_for_training()
            return len(validation_issues) == 0
    except:
        return False


def test_full_pipeline_compatibility(config: Dict[str, Any],
                                   model: torch.nn.Module,
                                   sample_batch: Any) -> Dict[str, Any]:
    """测试完整流水线兼容性"""
    results = {
        'data_factory': False,
        'trainer': False,
        'batch_processing': False,
        'errors': []
    }
    
    try:
        # 测试数据工厂
        legacy_factory = DataFactory(config)
        layer = get_compatibility_layer()
        unified_factory = layer.adapt_data_factory(legacy_factory)
        results['data_factory'] = True
        
        # 测试训练器
        from ..train.text_trainer import TextTrainer
        legacy_trainer = TextTrainer(
            config={'data': {'dataset_type': 'text'}}, 
            model=model, 
            data_factory=legacy_factory
        )
        universal_trainer = layer.adapt_trainer(legacy_trainer)
        results['trainer'] = True
        
        # 测试批处理
        unified_batch = layer.adapt_batch_data(sample_batch, "test")
        validation_issues = unified_batch.validate_for_training()
        results['batch_processing'] = len(validation_issues) == 0
        
    except Exception as e:
        results['errors'].append(str(e))
    
    return results


# === 自动发现和修复 ===

def auto_discover_compatibility_issues(project_path: str) -> Dict[str, List[str]]:
    """
    自动发现项目中的兼容性问题
    
    Args:
        project_path: 项目路径
        
    Returns:
        按文件分组的兼容性问题
    """
    import os
    import ast
    
    issues = {}
    
    for root, dirs, files in os.walk(project_path):
        for file in files:
            if file.endswith('.py'):
                file_path = os.path.join(root, file)
                file_issues = []
                
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    
                    # 简单的模式匹配检测
                    if 'DataFactory(' in content and 'UnifiedDataFactory' not in content:
                        file_issues.append('使用了legacy DataFactory')
                    
                    if 'BaseTrainer(' in content and 'UniversalTrainer' not in content:
                        file_issues.append('使用了legacy BaseTrainer')
                    
                    if 'DataLoader(' in content and 'unified' not in content.lower():
                        file_issues.append('直接使用了DataLoader')
                    
                    if file_issues:
                        issues[file_path] = file_issues
                        
                except Exception as e:
                    pass  # 跳过无法读取的文件
    
    return issues


def generate_migration_script(issues: Dict[str, List[str]]) -> str:
    """
    生成迁移脚本
    
    Args:
        issues: 兼容性问题字典
        
    Returns:
        迁移脚本内容
    """
    script_lines = [
        "#!/usr/bin/env python3",
        "\"\"\"",
        "自动生成的迁移脚本",
        "将legacy代码迁移到UnifiedBatch系统",
        "\"\"\"",
        "",
        "import re",
        "import os",
        "from pathlib import Path",
        "",
        "def migrate_file(file_path: str):",
        "    with open(file_path, 'r', encoding='utf-8') as f:",
        "        content = f.read()",
        "    ",
        "    # 替换imports",
        "    content = re.sub(",
        "        r'from.*DataFactory import DataFactory',",
        "        'from hyperbolic_rope.data.unified_data_factory import UnifiedDataFactory',",
        "        content",
        "    )",
        "    ",
        "    content = re.sub(",
        "        r'from.*BaseTrainer import BaseTrainer',",
        "        'from hyperbolic_rope.train.unified_trainer import UniversalTrainer',",
        "        content",
        "    )",
        "    ",
        "    # 替换类使用",
        "    content = content.replace('DataFactory(', 'UnifiedDataFactory(')",
        "    content = content.replace('BaseTrainer(', 'UniversalTrainer(')",
        "    ",
        "    with open(file_path, 'w', encoding='utf-8') as f:",
        "        f.write(content)",
        "",
        "# 迁移文件列表"
    ]
    
    for file_path, file_issues in issues.items():
        script_lines.append(f"migrate_file('{file_path}')  # Issues: {', '.join(file_issues)}")
    
    return "\n".join(script_lines)