"""
基础配置类

为H2-RoPE研究项目提供统一的配置管理：
- 模型配置：架构参数、H2-RoPE设置
- 训练配置：优化器、学习率、批次大小等
- 数据配置：数据集路径、预处理参数
- 实验配置：日志、检查点、评估设置
"""

import os
import json
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Union, List
from dataclasses import dataclass, field, asdict
import warnings


@dataclass
class H2RoPEConfig:
    """H2-RoPE位置编码配置"""
    
    # 基本参数
    dimension: int = 64  # 位置编码维度
    base_frequency: float = 10000.0  # 基础频率
    frequency_scaling: float = 1.0  # 频率缩放因子
    
    # 双曲参数
    hyperbolic_alpha_max: float = 8.0  # 最大双曲参数
    alpha_compression: str = "tanh"  # 压缩函数: tanh, clip, sigmoid
    frequency_decay_rate: float = 0.8  # 频率衰减率
    
    # 1D文本设置
    text_rope_type: str = "h2rope"  # rope, h2rope, hybrid
    text_hybrid_ratio: float = 0.3  # 混合比例(hybrid模式)
    text_learnable_freq: bool = True  # 是否学习频率
    
    # 2D视觉设置  
    vision_rope_type: str = "h2rope"  # rope, h2rope, hybrid
    vision_hybrid_ratio: float = 0.3
    vision_learnable_freq: bool = True
    vision_direction_init: str = "uniform"  # uniform, random, learned
    
    # 数值稳定性
    epsilon: float = 1e-6
    gradient_clipping: float = 1.0
    mixed_precision: bool = True


@dataclass 
class ModelConfig:
    """模型架构配置"""
    
    # 基本架构
    model_type: str = "transformer"  # transformer, vit, multimodal
    hidden_size: int = 768
    num_attention_heads: int = 12
    num_layers: int = 12
    intermediate_size: int = 3072
    
    # 注意力设置
    attention_dropout: float = 0.1
    hidden_dropout: float = 0.1
    max_sequence_length: int = 2048
    
    # 位置编码
    position_encoding: H2RoPEConfig = field(default_factory=H2RoPEConfig)
    
    # 词汇表
    vocab_size: int = 30522
    
    # 特殊设置
    use_flash_attention: bool = True
    use_gradient_checkpointing: bool = False
    
    # 任务相关
    num_classes: Optional[int] = None  # 分类任务类别数
    image_size: Optional[int] = None   # 图像尺寸
    patch_size: Optional[int] = None   # 视觉patch大小


@dataclass
class DataConfig:
    """数据配置"""
    
    # 数据路径
    data_root: str = "./data"
    dataset_name: str = "wikitext"
    dataset_type: str = "text"  # text, vision, multimodal
    
    # 数据集设置
    train_split: str = "train"
    val_split: str = "validation" 
    test_split: str = "test"
    
    # 文本设置
    max_text_length: int = 2048
    tokenizer_name: str = "bert-base-uncased"
    
    # 图像设置
    image_size: int = 224
    image_mean: List[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    image_std: List[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])
    
    # 数据增强
    use_augmentation: bool = True
    augmentation_strength: float = 0.3
    
    # 加载器设置
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 2
    
    # 质量控制
    min_quality_score: float = 0.6
    filter_duplicates: bool = True


@dataclass
class TrainingConfig:
    """训练配置"""
    
    # 基本训练设置
    num_epochs: int = 10
    max_steps: Optional[int] = None
    gradient_accumulation_steps: int = 1
    
    # 优化器设置
    optimizer: str = "adamw"  # adamw, adam, sgd
    learning_rate: float = 5e-4
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    
    # 学习率调度
    scheduler: str = "cosine"  # cosine, linear, constant, polynomial
    warmup_steps: int = 1000
    warmup_ratio: float = 0.1
    min_lr_ratio: float = 0.1
    
    # 正则化
    gradient_clipping: float = 1.0
    dropout: float = 0.1
    attention_dropout: float = 0.1
    
    # 混合精度
    use_mixed_precision: bool = True
    mixed_precision_dtype: str = "bfloat16"  # float16, bfloat16
    
    # 分布式训练
    distributed: bool = False
    world_size: int = 1
    local_rank: int = 0
    
    # 检查点
    save_strategy: str = "steps"  # steps, epoch, no
    save_steps: int = 1000
    save_total_limit: int = 5
    load_best_model_at_end: bool = True
    
    # 早停
    early_stopping: bool = False
    early_stopping_patience: int = 3
    early_stopping_threshold: float = 1e-4


@dataclass
class EvaluationConfig:
    """评估配置"""
    
    # 评估策略
    evaluation_strategy: str = "steps"  # steps, epoch, no
    eval_steps: int = 500
    eval_batch_size: Optional[int] = None  # 默认使用训练batch_size
    
    # 评估指标
    primary_metric: str = "loss"  # loss, accuracy, bleu, rouge等
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    
    # 长上下文评估
    eval_context_lengths: List[int] = field(default_factory=lambda: [2048, 4096, 8192])
    eval_distance_intervals: List[int] = field(default_factory=lambda: [512, 1024, 2048, 4096])
    
    # 视觉评估
    eval_image_sizes: List[int] = field(default_factory=lambda: [224, 384, 448])
    eval_scales: List[float] = field(default_factory=lambda: [0.8, 1.0, 1.2])
    
    # 多模态评估
    eval_retrieval_k: List[int] = field(default_factory=lambda: [1, 5, 10])
    eval_max_images: int = 8


@dataclass
class ExperimentConfig:
    """实验配置"""
    
    # 实验信息
    experiment_name: str = "h2rope_experiment"
    experiment_type: str = "basic"  # basic, ablation, comparison, long_context
    description: str = ""
    tags: List[str] = field(default_factory=list)
    
    # 输出目录
    output_dir: str = "./outputs"
    logging_dir: str = "./logs"
    cache_dir: str = "./cache"
    
    # 日志设置
    logging_level: str = "INFO"
    log_interval: int = 100
    use_wandb: bool = False
    use_tensorboard: bool = True
    wandb_project: str = "h2-rope-research"
    
    # 随机种子
    seed: int = 42
    deterministic: bool = True
    
    # 硬件设置
    device: str = "auto"  # auto, cpu, cuda, mps
    num_gpus: int = 1
    gpu_memory_limit: Optional[float] = None  # GB
    
    # 调试设置
    debug: bool = False
    overfit_batches: int = 0  # 调试时过拟合的批次数
    fast_dev_run: bool = False  # 快速开发运行
    
    # 资源监控
    monitor_gpu_memory: bool = True
    monitor_system_resources: bool = True


@dataclass
class H2RoPEExperimentConfig:
    """H2-RoPE完整实验配置"""
    
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    
    def __post_init__(self):
        """配置后处理"""
        # 自动设置一些相关参数
        if self.data.dataset_type == "vision" and self.data.image_size:
            self.model.image_size = self.data.image_size
        
        if self.evaluation.eval_batch_size is None:
            self.evaluation.eval_batch_size = self.data.batch_size
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)
    
    def save(self, filepath: Union[str, Path]):
        """保存配置到文件"""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        config_dict = self.to_dict()
        
        if filepath.suffix == '.json':
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, indent=2, ensure_ascii=False)
        elif filepath.suffix in ['.yml', '.yaml']:
            with open(filepath, 'w', encoding='utf-8') as f:
                yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)
        else:
            raise ValueError(f"不支持的配置文件格式: {filepath.suffix}")
    
    @classmethod
    def load(cls, filepath: Union[str, Path]) -> 'H2RoPEExperimentConfig':
        """从文件加载配置"""
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"配置文件不存在: {filepath}")
        
        if filepath.suffix == '.json':
            with open(filepath, 'r', encoding='utf-8') as f:
                config_dict = json.load(f)
        elif filepath.suffix in ['.yml', '.yaml']:
            with open(filepath, 'r', encoding='utf-8') as f:
                config_dict = yaml.safe_load(f)
        else:
            raise ValueError(f"不支持的配置文件格式: {filepath.suffix}")
        
        return cls.from_dict(config_dict)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'H2RoPEExperimentConfig':
        """从字典创建配置"""
        # 递归创建嵌套配置对象
        model_config = ModelConfig(**config_dict.get('model', {}))
        if 'position_encoding' in config_dict.get('model', {}):
            model_config.position_encoding = H2RoPEConfig(**config_dict['model']['position_encoding'])
        
        data_config = DataConfig(**config_dict.get('data', {}))
        training_config = TrainingConfig(**config_dict.get('training', {}))
        evaluation_config = EvaluationConfig(**config_dict.get('evaluation', {}))
        experiment_config = ExperimentConfig(**config_dict.get('experiment', {}))
        
        return cls(
            model=model_config,
            data=data_config, 
            training=training_config,
            evaluation=evaluation_config,
            experiment=experiment_config
        )
    
    def validate(self) -> List[str]:
        """验证配置的有效性"""
        warnings_list = []
        
        # 验证模型配置
        if self.model.hidden_size % self.model.num_attention_heads != 0:
            warnings_list.append("hidden_size应该能被num_attention_heads整除")
        
        # 验证数据配置
        if self.data.batch_size <= 0:
            warnings_list.append("batch_size应该大于0")
        
        if self.data.max_text_length > self.model.max_sequence_length:
            warnings_list.append("max_text_length超过了模型的max_sequence_length")
        
        # 验证训练配置
        if self.training.learning_rate <= 0:
            warnings_list.append("learning_rate应该大于0")
        
        if self.training.gradient_accumulation_steps <= 0:
            warnings_list.append("gradient_accumulation_steps应该大于0")
        
        # 验证H2-RoPE配置
        h2rope_config = self.model.position_encoding
        if h2rope_config.hyperbolic_alpha_max <= 0:
            warnings_list.append("hyperbolic_alpha_max应该大于0")
        
        return warnings_list
    
    def get_effective_batch_size(self) -> int:
        """获取有效批次大小"""
        return self.data.batch_size * self.training.gradient_accumulation_steps * self.experiment.num_gpus
    
    def get_total_steps(self, dataset_size: int) -> int:
        """计算总训练步数"""
        effective_batch_size = self.get_effective_batch_size()
        steps_per_epoch = dataset_size // effective_batch_size
        
        if self.training.max_steps:
            return self.training.max_steps
        else:
            return steps_per_epoch * self.training.num_epochs
    
    def create_experiment_name(self) -> str:
        """创建实验名称"""
        if self.experiment.experiment_name != "h2rope_experiment":
            return self.experiment.experiment_name
        
        # 基于配置自动生成实验名称
        name_parts = [
            f"h2rope",
            f"{self.data.dataset_name}",
            f"{self.model.position_encoding.text_rope_type}",
            f"lr{self.training.learning_rate}",
            f"bs{self.data.batch_size}"
        ]
        
        if self.model.position_encoding.text_rope_type == "hybrid":
            name_parts.append(f"ratio{self.model.position_encoding.text_hybrid_ratio}")
        
        return "_".join(name_parts)


def create_preset_configs() -> Dict[str, H2RoPEExperimentConfig]:
    """创建预设配置"""
    
    configs = {}
    
    # 基础文本实验
    text_config = H2RoPEExperimentConfig()
    text_config.experiment.experiment_name = "text_basic"
    text_config.data.dataset_name = "wikitext"
    text_config.data.dataset_type = "text"
    text_config.data.max_text_length = 2048
    text_config.model.position_encoding.text_rope_type = "h2rope"
    configs["text_basic"] = text_config
    
    # 长上下文实验
    long_context_config = H2RoPEExperimentConfig()
    long_context_config.experiment.experiment_name = "long_context"
    long_context_config.experiment.experiment_type = "long_context"
    long_context_config.data.dataset_name = "longbench"
    long_context_config.data.max_text_length = 8192
    long_context_config.model.max_sequence_length = 8192
    long_context_config.data.batch_size = 4  # 减小batch size
    long_context_config.evaluation.eval_context_lengths = [2048, 4096, 8192, 16384]
    configs["long_context"] = long_context_config
    
    # 视觉实验
    vision_config = H2RoPEExperimentConfig()
    vision_config.experiment.experiment_name = "vision_basic"
    vision_config.data.dataset_name = "imagenet"
    vision_config.data.dataset_type = "vision" 
    vision_config.data.image_size = 224
    vision_config.model.model_type = "vit"
    vision_config.model.image_size = 224
    vision_config.model.patch_size = 16
    vision_config.model.position_encoding.vision_rope_type = "h2rope"
    configs["vision_basic"] = vision_config
    
    # 多模态实验
    multimodal_config = H2RoPEExperimentConfig()
    multimodal_config.experiment.experiment_name = "multimodal_basic"
    multimodal_config.data.dataset_name = "flickr30k"
    multimodal_config.data.dataset_type = "multimodal"
    multimodal_config.model.model_type = "multimodal"
    multimodal_config.data.batch_size = 16
    configs["multimodal_basic"] = multimodal_config
    
    # 消融研究
    ablation_config = H2RoPEExperimentConfig()
    ablation_config.experiment.experiment_name = "ablation_study"
    ablation_config.experiment.experiment_type = "ablation"
    ablation_config.data.use_augmentation = False  # 消融研究关闭增强
    ablation_config.experiment.deterministic = True
    configs["ablation"] = ablation_config
    
    return configs


# 导出主要类
__all__ = [
    'H2RoPEConfig',
    'ModelConfig',
    'DataConfig', 
    'TrainingConfig',
    'EvaluationConfig',
    'ExperimentConfig',
    'H2RoPEExperimentConfig',
    'create_preset_configs'
]