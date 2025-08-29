"""
实验管理器

H2-RoPE研究项目的统一实验管理接口：
- 自动化实验流程
- 消融研究和对比实验
- 结果汇总和分析
- 多实验并行管理
- 与data模块深度集成
"""

import os
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Callable
from datetime import datetime
import logging

import torch
import torch.nn as nn

from .base_trainer import BaseTrainer
from .text_trainer import TextTrainer
from .vision_trainer import VisionTrainer
from .multimodal_trainer import MultimodalTrainer
from . import create_trainer
from .config_adapter import UniversalConfigAdapter, ConfigTransformationError

from ..configs.base_config import H2RoPEExperimentConfig, create_preset_configs
from ..data import DataFactory
from ..utils.logging_utils import ExperimentLogger
from ..utils.metrics.evaluation_metrics import MetricAggregator


class ExperimentManager:
    """实验管理器 - 统一管理H2-RoPE研究实验"""
    
    def __init__(self, 
                 base_config: Optional[H2RoPEExperimentConfig] = None,
                 model_factory: Optional[Callable] = None,
                 data_factory: Optional[DataFactory] = None,
                 output_dir: str = "./experiments"):
        
        self.base_config = base_config
        self.model_factory = model_factory
        self.data_factory = data_factory
        self.output_dir = Path(output_dir)
        
        # 创建输出目录
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 日志设置
        self.logger = self._setup_logger()
        
        # 实验历史
        self.experiment_history = []
        self.current_experiment = None
        
        # 结果汇总
        self.results_aggregator = MetricAggregator()
        
        self.logger.info(f"实验管理器初始化完成，输出目录: {self.output_dir}")
    
    def _setup_logger(self) -> logging.Logger:
        """设置日志"""
        logger = logging.getLogger("H2RoPE.ExperimentManager")
        logger.setLevel(logging.INFO)
        
        # 文件处理器
        log_file = self.output_dir / "experiment_manager.log"
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(file_formatter)
        
        # 控制台处理器
        console_handler = logging.StreamHandler()
        console_formatter = logging.Formatter('%(levelname)s - %(message)s')
        console_handler.setFormatter(console_formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
    
    def run_single_experiment(self, 
                             config: Union[H2RoPEExperimentConfig, str, Dict[str, Any]],
                             model: Optional[nn.Module] = None,
                             resume_from: Optional[str] = None) -> Dict[str, Any]:
        """
        运行单个实验
        
        Args:
            config: 实验配置（配置对象、预设名称或字典）
            model: 预定义的模型（可选）
            resume_from: 恢复训练的检查点路径（可选）
            
        Returns:
            实验结果字典
        """
        
        # 处理配置
        if isinstance(config, str):
            # 预设配置名称
            preset_configs = create_preset_configs()
            if config in preset_configs:
                exp_config = preset_configs[config]
            else:
                raise ValueError(f"未知的预设配置: {config}")
        elif isinstance(config, dict):
            # 字典配置
            exp_config = H2RoPEExperimentConfig.from_dict(config)
        else:
            # 直接使用配置对象
            exp_config = config
        
        # 验证配置
        warnings = exp_config.validate()
        if warnings:
            for warning in warnings:
                self.logger.warning(f"配置警告: {warning}")
        
        # 创建实验名称和目录
        experiment_name = exp_config.create_experiment_name()
        experiment_dir = self.output_dir / experiment_name
        experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # 更新配置中的输出目录
        exp_config.experiment.output_dir = str(experiment_dir)
        exp_config.experiment.experiment_name = experiment_name
        
        self.logger.info(f"开始实验: {experiment_name}")
        self.logger.info(f"实验目录: {experiment_dir}")
        
        # 保存配置
        config_file = experiment_dir / "config.yaml"
        exp_config.save(config_file)
        
        try:
            # 创建配置适配器，解决配置传递链类型不一致问题
            config_adapter = UniversalConfigAdapter(exp_config)
            
            # 验证所有配置
            adapter_warnings = config_adapter.validate_all_configs()
            if adapter_warnings:
                for warning in adapter_warnings:
                    self.logger.warning(f"配置适配器警告: {warning}")
            
            # 创建数据工厂（使用适配后的字典配置）
            if self.data_factory is None:
                try:
                    data_factory_config = config_adapter.for_data_factory()
                    data_factory = DataFactory(data_factory_config)
                    self.logger.info("使用配置适配器创建DataFactory")
                except ConfigTransformationError as e:
                    self.logger.error(f"配置适配失败，回退到原方法: {e}")
                    data_factory = DataFactory(exp_config.data.to_dict())
            else:
                data_factory = self.data_factory
            
            # 创建或使用模型（使用原始配置对象）
            if model is None:
                if self.model_factory is None:
                    raise ValueError("需要提供model_factory或直接提供model")
                model_config = config_adapter.for_model_factory()
                model = self.model_factory(model_config)
            
            # 创建训练器（使用桥接配置，整合数据工厂的变更）
            try:
                trainer_config = config_adapter.for_trainer()
                trainer = create_trainer(trainer_config, model, data_factory)
                self.logger.info("使用配置桥接创建训练器")
            except ConfigTransformationError as e:
                self.logger.error(f"训练器配置桥接失败，回退到原方法: {e}")
                trainer = create_trainer(exp_config, model, data_factory)
            
            # 恢复检查点（如果指定）
            if resume_from:
                trainer.load_checkpoint(resume_from)
                self.logger.info(f"从检查点恢复训练: {resume_from}")
            
            # 记录当前实验
            self.current_experiment = {
                'name': experiment_name,
                'config': exp_config,
                'trainer': trainer,
                'start_time': datetime.now(),
                'status': 'running'
            }
            
            # 执行训练
            self.logger.info("开始训练...")
            start_time = time.time()
            
            trainer.train()
            
            training_time = time.time() - start_time
            
            # 实验完成
            self.current_experiment['status'] = 'completed'
            self.current_experiment['end_time'] = datetime.now()
            self.current_experiment['training_time'] = training_time
            
            # 收集结果
            results = self._collect_experiment_results(trainer, exp_config, training_time)
            
            # 保存结果
            results_file = experiment_dir / "results.json"
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False, default=str)
            
            # 添加到历史
            self.experiment_history.append({
                'name': experiment_name,
                'config': exp_config.to_dict(),
                'results': results,
                'timestamp': datetime.now().isoformat()
            })
            
            self.logger.info(f"实验完成: {experiment_name}")
            self.logger.info(f"训练时间: {training_time:.2f}秒")
            
            return results
            
        except Exception as e:
            self.logger.error(f"实验失败: {e}")
            if self.current_experiment:
                self.current_experiment['status'] = 'failed'
                self.current_experiment['error'] = str(e)
            raise
        
        finally:
            # 清理当前实验引用
            self.current_experiment = None
    
    def run_ablation_study(self, 
                          base_config: Union[H2RoPEExperimentConfig, str],
                          ablation_params: List[Dict[str, Any]],
                          model_factory: Optional[Callable] = None) -> Dict[str, Any]:
        """
        运行消融研究
        
        Args:
            base_config: 基础配置
            ablation_params: 消融参数列表，每个元素是要修改的参数字典
            model_factory: 模型工厂函数
            
        Returns:
            消融研究结果汇总
        """
        
        self.logger.info("开始消融研究...")
        
        # 处理基础配置
        if isinstance(base_config, str):
            preset_configs = create_preset_configs()
            base_exp_config = preset_configs.get(base_config, preset_configs['ablation'])
        else:
            base_exp_config = base_config
        
        # 设置为消融研究模式
        base_exp_config.experiment.experiment_type = 'ablation'
        
        ablation_results = {}
        
        for i, params in enumerate(ablation_params):
            # 创建修改后的配置
            ablation_config = H2RoPEExperimentConfig.from_dict(base_exp_config.to_dict())
            
            # 应用消融参数
            self._apply_config_changes(ablation_config, params)
            
            # 创建实验名称
            param_names = "_".join([f"{k}_{v}" for k, v in params.items()])
            experiment_name = f"ablation_{i}_{param_names}"
            ablation_config.experiment.experiment_name = experiment_name
            
            self.logger.info(f"运行消融实验 {i+1}/{len(ablation_params)}: {experiment_name}")
            
            try:
                # 运行实验
                results = self.run_single_experiment(
                    ablation_config, 
                    model=model_factory(ablation_config) if model_factory else None
                )
                
                ablation_results[experiment_name] = {
                    'params': params,
                    'results': results
                }
                
            except Exception as e:
                self.logger.error(f"消融实验失败: {experiment_name}, 错误: {e}")
                ablation_results[experiment_name] = {
                    'params': params,
                    'results': None,
                    'error': str(e)
                }
        
        # 生成消融研究报告
        ablation_summary = self._generate_ablation_summary(ablation_results)
        
        # 保存消融研究结果
        ablation_dir = self.output_dir / "ablation_study"
        ablation_dir.mkdir(exist_ok=True)
        
        summary_file = ablation_dir / f"ablation_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(ablation_summary, f, indent=2, ensure_ascii=False, default=str)
        
        self.logger.info(f"消融研究完成，结果保存至: {summary_file}")
        
        return ablation_summary
    
    def run_comparison_study(self, 
                           configs: List[Union[H2RoPEExperimentConfig, str]],
                           model_factory: Optional[Callable] = None) -> Dict[str, Any]:
        """
        运行对比研究
        
        Args:
            configs: 配置列表
            model_factory: 模型工厂函数
            
        Returns:
            对比研究结果
        """
        
        self.logger.info(f"开始对比研究，共{len(configs)}个配置...")
        
        comparison_results = {}
        
        for i, config in enumerate(configs):
            # 处理配置
            if isinstance(config, str):
                preset_configs = create_preset_configs()
                exp_config = preset_configs.get(config, create_preset_configs()['text_basic'])
                experiment_name = config
            else:
                exp_config = config
                experiment_name = exp_config.experiment.experiment_name
            
            # 设置为对比研究模式
            exp_config.experiment.experiment_type = 'comparison'
            
            self.logger.info(f"运行对比实验 {i+1}/{len(configs)}: {experiment_name}")
            
            try:
                # 运行实验
                results = self.run_single_experiment(
                    exp_config,
                    model=model_factory(exp_config) if model_factory else None
                )
                
                comparison_results[experiment_name] = results
                
            except Exception as e:
                self.logger.error(f"对比实验失败: {experiment_name}, 错误: {e}")
                comparison_results[experiment_name] = {
                    'error': str(e)
                }
        
        # 生成对比报告
        comparison_summary = self._generate_comparison_summary(comparison_results)
        
        # 保存对比研究结果
        comparison_dir = self.output_dir / "comparison_study" 
        comparison_dir.mkdir(exist_ok=True)
        
        summary_file = comparison_dir / f"comparison_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(comparison_summary, f, indent=2, ensure_ascii=False, default=str)
        
        self.logger.info(f"对比研究完成，结果保存至: {summary_file}")
        
        return comparison_summary
    
    def _collect_experiment_results(self, 
                                   trainer: BaseTrainer, 
                                   config: H2RoPEExperimentConfig,
                                   training_time: float) -> Dict[str, Any]:
        """收集实验结果"""
        
        results = {
            'experiment_info': {
                'name': config.experiment.experiment_name,
                'type': config.experiment.experiment_type,
                'training_time': training_time,
                'dataset': config.data.dataset_name,
                'model_type': config.model.model_type,
                'position_encoding': config.model.position_encoding.text_rope_type
            },
            'training_config': {
                'learning_rate': config.training.learning_rate,
                'batch_size': config.data.batch_size,
                'num_epochs': config.training.num_epochs,
                'max_steps': trainer.global_step
            }
        }
        
        # 收集最终评估结果
        if hasattr(trainer, 'eval_dataloader') and trainer.eval_dataloader:
            final_eval_metrics = trainer.evaluate()
            results['final_metrics'] = final_eval_metrics
        
        # 收集最佳指标
        if trainer.best_metric is not None:
            results['best_metric'] = trainer.best_metric
        
        # 收集模型信息
        model_info = trainer._get_model_info()
        results['model_info'] = model_info
        
        return results
    
    def _apply_config_changes(self, config: H2RoPEExperimentConfig, changes: Dict[str, Any]):
        """应用配置更改"""
        for key, value in changes.items():
            # 支持嵌套键，如 "model.hidden_size" 或 "position_encoding.text_rope_type"
            keys = key.split('.')
            obj = config
            
            # 导航到目标对象
            for k in keys[:-1]:
                obj = getattr(obj, k)
            
            # 设置值
            setattr(obj, keys[-1], value)
    
    def _generate_ablation_summary(self, ablation_results: Dict[str, Any]) -> Dict[str, Any]:
        """生成消融研究摘要"""
        
        summary = {
            'study_type': 'ablation',
            'timestamp': datetime.now().isoformat(),
            'total_experiments': len(ablation_results),
            'successful_experiments': sum(1 for r in ablation_results.values() 
                                        if r.get('results') is not None),
            'results': ablation_results
        }
        
        # 分析关键指标的影响
        metric_analysis = {}
        
        # 收集所有成功实验的指标
        all_metrics = {}
        for exp_name, exp_data in ablation_results.items():
            if exp_data.get('results') and 'final_metrics' in exp_data['results']:
                metrics = exp_data['results']['final_metrics']
                for metric_name, metric_value in metrics.items():
                    if metric_name not in all_metrics:
                        all_metrics[metric_name] = []
                    all_metrics[metric_name].append({
                        'experiment': exp_name,
                        'params': exp_data['params'],
                        'value': metric_value
                    })
        
        # 分析每个指标
        for metric_name, metric_data in all_metrics.items():
            if len(metric_data) > 1:
                values = [d['value'] for d in metric_data]
                best_idx = np.argmax(values) if 'accuracy' in metric_name.lower() or 'recall' in metric_name.lower() else np.argmin(values)
                worst_idx = np.argmin(values) if 'accuracy' in metric_name.lower() or 'recall' in metric_name.lower() else np.argmax(values)
                
                metric_analysis[metric_name] = {
                    'best': {
                        'value': values[best_idx],
                        'experiment': metric_data[best_idx]['experiment'],
                        'params': metric_data[best_idx]['params']
                    },
                    'worst': {
                        'value': values[worst_idx],
                        'experiment': metric_data[worst_idx]['experiment'], 
                        'params': metric_data[worst_idx]['params']
                    },
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'improvement': values[best_idx] - values[worst_idx]
                }
        
        summary['metric_analysis'] = metric_analysis
        
        return summary
    
    def _generate_comparison_summary(self, comparison_results: Dict[str, Any]) -> Dict[str, Any]:
        """生成对比研究摘要"""
        
        summary = {
            'study_type': 'comparison',
            'timestamp': datetime.now().isoformat(),
            'total_experiments': len(comparison_results),
            'successful_experiments': sum(1 for r in comparison_results.values() 
                                        if 'error' not in r),
            'results': comparison_results
        }
        
        # 创建性能排行榜
        leaderboard = {}
        
        # 收集所有指标
        all_metrics = set()
        for exp_data in comparison_results.values():
            if 'final_metrics' in exp_data:
                all_metrics.update(exp_data['final_metrics'].keys())
        
        # 为每个指标创建排行榜
        for metric in all_metrics:
            metric_scores = []
            
            for exp_name, exp_data in comparison_results.items():
                if 'final_metrics' in exp_data and metric in exp_data['final_metrics']:
                    metric_scores.append({
                        'experiment': exp_name,
                        'score': exp_data['final_metrics'][metric]
                    })
            
            if metric_scores:
                # 排序（根据指标类型决定升序还是降序）
                reverse_sort = ('accuracy' in metric.lower() or 'recall' in metric.lower() 
                              or 'precision' in metric.lower() or 'f1' in metric.lower())
                metric_scores.sort(key=lambda x: x['score'], reverse=reverse_sort)
                
                leaderboard[metric] = metric_scores
        
        summary['leaderboard'] = leaderboard
        
        return summary
    
    def get_experiment_status(self) -> Dict[str, Any]:
        """获取当前实验状态"""
        status = {
            'total_experiments': len(self.experiment_history),
            'output_directory': str(self.output_dir),
            'current_experiment': None
        }
        
        if self.current_experiment:
            status['current_experiment'] = {
                'name': self.current_experiment['name'],
                'status': self.current_experiment['status'],
                'start_time': self.current_experiment['start_time'].isoformat(),
                'running_time': (datetime.now() - self.current_experiment['start_time']).total_seconds()
            }
        
        return status
    
    def save_experiment_history(self, filepath: Optional[str] = None):
        """保存实验历史"""
        if filepath is None:
            filepath = self.output_dir / "experiment_history.json"
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.experiment_history, f, indent=2, ensure_ascii=False, default=str)
        
        self.logger.info(f"实验历史已保存至: {filepath}")


# 导入必要模块以便计算
import numpy as np

# 导出类
__all__ = [
    'ExperimentManager'
]