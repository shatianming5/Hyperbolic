"""
日志和监控工具

为H2-RoPE研究提供全面的日志记录和实验监控：
- 结构化日志记录
- 训练进度监控  
- 实验结果追踪
- 性能分析和可视化
"""

import os
import sys
import json
import time
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
from datetime import datetime
import warnings

# 可选依赖处理
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

try:
    import tensorboard
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOTTING = True
except ImportError:
    HAS_PLOTTING = False


class ExperimentLogger:
    """实验日志记录器"""
    
    def __init__(self, 
                 experiment_name: str,
                 log_dir: str = "./logs",
                 use_wandb: bool = False,
                 use_tensorboard: bool = True,
                 wandb_project: str = "h2-rope-research"):
        
        self.experiment_name = experiment_name
        self.log_dir = Path(log_dir)
        self.start_time = datetime.now()
        
        # 创建实验专用目录
        self.experiment_dir = self.log_dir / experiment_name / self.start_time.strftime("%Y%m%d_%H%M%S")
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置基础日志
        self.logger = self._setup_basic_logger()
        
        # 设置外部日志工具
        self.wandb_logger = None
        self.tensorboard_logger = None
        
        if use_wandb and HAS_WANDB:
            self._setup_wandb(wandb_project)
        
        if use_tensorboard and HAS_TENSORBOARD:
            self._setup_tensorboard()
        
        # 日志缓存
        self.metrics_history = []
        self.step_counter = 0
        
        self.logger.info(f"实验开始: {experiment_name}")
        self.logger.info(f"日志目录: {self.experiment_dir}")
    
    def _setup_basic_logger(self) -> logging.Logger:
        """设置基础日志记录器"""
        logger = logging.getLogger(f"H2RoPE.{self.experiment_name}")
        logger.setLevel(logging.INFO)
        
        # 清除已有的处理器
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
        
        # 文件处理器
        file_handler = logging.FileHandler(
            self.experiment_dir / "experiment.log",
            encoding='utf-8'
        )
        file_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(file_formatter)
        
        # 控制台处理器
        console_handler = logging.StreamHandler(sys.stdout)
        console_formatter = logging.Formatter(
            '%(levelname)s - %(message)s'
        )
        console_handler.setFormatter(console_formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
    
    def _setup_wandb(self, project_name: str):
        """设置W&B日志"""
        try:
            self.wandb_logger = wandb.init(
                project=project_name,
                name=self.experiment_name,
                dir=str(self.experiment_dir),
                resume="allow"
            )
            self.logger.info("W&B 日志记录已启用")
        except Exception as e:
            self.logger.warning(f"W&B 初始化失败: {e}")
            self.wandb_logger = None
    
    def _setup_tensorboard(self):
        """设置TensorBoard日志"""
        try:
            tb_dir = self.experiment_dir / "tensorboard"
            tb_dir.mkdir(exist_ok=True)
            self.tensorboard_logger = SummaryWriter(str(tb_dir))
            self.logger.info(f"TensorBoard 日志记录已启用: {tb_dir}")
        except Exception as e:
            self.logger.warning(f"TensorBoard 初始化失败: {e}")
            self.tensorboard_logger = None
    
    def log_config(self, config: Dict[str, Any]):
        """记录实验配置"""
        config_file = self.experiment_dir / "config.json"
        
        # 保存配置到文件
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False, default=str)
        
        # 记录到日志
        self.logger.info("实验配置:")
        for key, value in config.items():
            self.logger.info(f"  {key}: {value}")
        
        # 记录到外部工具
        if self.wandb_logger:
            self.wandb_logger.config.update(config)
        
        if self.tensorboard_logger:
            # TensorBoard记录配置文本
            config_text = json.dumps(config, indent=2, ensure_ascii=False, default=str)
            self.tensorboard_logger.add_text("config", config_text, 0)
    
    def log_metrics(self, metrics: Dict[str, Union[float, int]], step: Optional[int] = None):
        """记录训练指标"""
        if step is None:
            step = self.step_counter
            self.step_counter += 1
        
        # 记录到历史
        metric_entry = {
            'step': step,
            'timestamp': datetime.now().isoformat(),
            **metrics
        }
        self.metrics_history.append(metric_entry)
        
        # 记录到日志文件
        metric_str = ", ".join([f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}" 
                               for k, v in metrics.items()])
        self.logger.info(f"Step {step} - {metric_str}")
        
        # 记录到外部工具
        if self.wandb_logger:
            self.wandb_logger.log(metrics, step=step)
        
        if self.tensorboard_logger:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    self.tensorboard_logger.add_scalar(key, value, step)
    
    def log_model_info(self, model_info: Dict[str, Any]):
        """记录模型信息"""
        self.logger.info("模型信息:")
        for key, value in model_info.items():
            self.logger.info(f"  {key}: {value}")
        
        # 保存到文件
        model_info_file = self.experiment_dir / "model_info.json"
        with open(model_info_file, 'w', encoding='utf-8') as f:
            json.dump(model_info, f, indent=2, ensure_ascii=False, default=str)
        
        # 记录到外部工具
        if self.tensorboard_logger:
            info_text = json.dumps(model_info, indent=2, ensure_ascii=False, default=str)
            self.tensorboard_logger.add_text("model_info", info_text, 0)
    
    def log_data_info(self, data_info: Dict[str, Any]):
        """记录数据集信息"""
        self.logger.info("数据集信息:")
        for key, value in data_info.items():
            self.logger.info(f"  {key}: {value}")
        
        # 保存到文件
        data_info_file = self.experiment_dir / "data_info.json"
        with open(data_info_file, 'w', encoding='utf-8') as f:
            json.dump(data_info, f, indent=2, ensure_ascii=False, default=str)
    
    def log_attention_weights(self, attention_weights, step: int, layer_name: str = "attention"):
        """记录注意力权重可视化"""
        if self.tensorboard_logger and HAS_PLOTTING:
            try:
                # 取第一个样本的注意力权重用于可视化
                attn = attention_weights[0].cpu().numpy()  # [heads, seq_len, seq_len]
                
                # 平均所有头
                attn_avg = attn.mean(axis=0)
                
                # 创建热力图
                fig, ax = plt.subplots(figsize=(10, 8))
                sns.heatmap(attn_avg, cmap='Blues', ax=ax)
                ax.set_title(f"{layer_name} Attention Weights (Step {step})")
                ax.set_xlabel("Key Position")
                ax.set_ylabel("Query Position")
                
                # 记录到TensorBoard
                self.tensorboard_logger.add_figure(f"{layer_name}/attention_heatmap", fig, step)
                plt.close(fig)
                
            except Exception as e:
                self.logger.warning(f"注意力权重可视化失败: {e}")
    
    def log_distance_performance_curve(self, distance_data: Dict[str, Any], step: int):
        """记录距离-性能曲线"""
        if self.tensorboard_logger and HAS_PLOTTING:
            try:
                distances = list(distance_data['distance_curve'].keys())
                performances = [distance_data['distance_curve'][d]['mean_performance'] 
                              for d in distances]
                
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.plot(distances, performances, 'b-o')
                ax.set_xlabel("Distance")
                ax.set_ylabel("Performance")
                ax.set_title(f"Distance-Performance Curve (Step {step})")
                ax.grid(True)
                
                self.tensorboard_logger.add_figure("analysis/distance_performance", fig, step)
                plt.close(fig)
                
            except Exception as e:
                self.logger.warning(f"距离-性能曲线绘制失败: {e}")
    
    def save_checkpoint_info(self, checkpoint_path: str, metrics: Dict[str, float]):
        """保存检查点信息"""
        checkpoint_info = {
            'checkpoint_path': checkpoint_path,
            'save_time': datetime.now().isoformat(),
            'step': self.step_counter,
            'metrics': metrics
        }
        
        # 保存到检查点信息文件
        checkpoints_file = self.experiment_dir / "checkpoints.jsonl"
        with open(checkpoints_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(checkpoint_info, ensure_ascii=False) + '\n')
        
        self.logger.info(f"检查点已保存: {checkpoint_path}")
        for key, value in metrics.items():
            self.logger.info(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")
    
    def log_error(self, error: Exception, context: str = ""):
        """记录错误信息"""
        error_info = {
            'timestamp': datetime.now().isoformat(),
            'error_type': type(error).__name__,
            'error_message': str(error),
            'context': context,
            'step': self.step_counter
        }
        
        self.logger.error(f"错误发生 - {context}: {error}")
        
        # 保存错误到文件
        errors_file = self.experiment_dir / "errors.jsonl"
        with open(errors_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(error_info, ensure_ascii=False) + '\n')
    
    def close(self):
        """关闭日志记录器"""
        # 保存完整的指标历史
        if self.metrics_history:
            metrics_file = self.experiment_dir / "metrics_history.json"
            with open(metrics_file, 'w', encoding='utf-8') as f:
                json.dump(self.metrics_history, f, indent=2, ensure_ascii=False)
        
        # 记录实验结束信息
        end_time = datetime.now()
        duration = end_time - self.start_time
        
        summary = {
            'experiment_name': self.experiment_name,
            'start_time': self.start_time.isoformat(),
            'end_time': end_time.isoformat(),
            'duration_seconds': duration.total_seconds(),
            'total_steps': self.step_counter,
            'log_directory': str(self.experiment_dir)
        }
        
        summary_file = self.experiment_dir / "experiment_summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"实验结束. 总耗时: {duration}")
        self.logger.info(f"实验摘要已保存: {summary_file}")
        
        # 关闭外部日志工具
        if self.wandb_logger:
            wandb.finish()
        
        if self.tensorboard_logger:
            self.tensorboard_logger.close()


class ProgressTracker:
    """训练进度追踪器"""
    
    def __init__(self, total_steps: int, log_interval: int = 100):
        self.total_steps = total_steps
        self.log_interval = log_interval
        self.current_step = 0
        self.start_time = time.time()
        self.step_times = []
        
    def update(self, step: int = None) -> Dict[str, Any]:
        """更新进度"""
        if step is not None:
            self.current_step = step
        else:
            self.current_step += 1
            
        current_time = time.time()
        
        # 记录步骤时间
        if len(self.step_times) > 0:
            step_duration = current_time - self.step_times[-1]
        else:
            step_duration = 0
            
        self.step_times.append(current_time)
        
        # 计算统计信息
        elapsed_time = current_time - self.start_time
        progress_ratio = self.current_step / self.total_steps
        
        # 估算剩余时间
        if progress_ratio > 0:
            estimated_total_time = elapsed_time / progress_ratio
            remaining_time = estimated_total_time - elapsed_time
        else:
            remaining_time = 0
        
        # 计算平均步骤时间（最近100步）
        recent_step_times = self.step_times[-100:]
        if len(recent_step_times) > 1:
            recent_durations = [recent_step_times[i] - recent_step_times[i-1] 
                               for i in range(1, len(recent_step_times))]
            avg_step_time = sum(recent_durations) / len(recent_durations)
            steps_per_second = 1.0 / avg_step_time if avg_step_time > 0 else 0
        else:
            avg_step_time = 0
            steps_per_second = 0
        
        return {
            'step': self.current_step,
            'total_steps': self.total_steps,
            'progress': progress_ratio * 100,
            'elapsed_time': elapsed_time,
            'remaining_time': remaining_time,
            'avg_step_time': avg_step_time,
            'steps_per_second': steps_per_second,
            'current_step_time': step_duration
        }
    
    def should_log(self) -> bool:
        """判断是否应该记录日志"""
        return self.current_step % self.log_interval == 0
    
    def format_time(self, seconds: float) -> str:
        """格式化时间显示"""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            return f"{seconds/60:.1f}m"
        else:
            return f"{seconds/3600:.1f}h"
    
    def get_progress_string(self) -> str:
        """获取进度字符串"""
        info = self.update()
        
        progress_str = f"[{info['step']}/{info['total_steps']} "
        progress_str += f"({info['progress']:.1f}%)] "
        progress_str += f"Elapsed: {self.format_time(info['elapsed_time'])}, "
        progress_str += f"Remaining: {self.format_time(info['remaining_time'])}, "
        progress_str += f"Speed: {info['steps_per_second']:.1f} steps/s"
        
        return progress_str


def setup_distributed_logging(rank: int, world_size: int):
    """设置分布式训练日志"""
    if rank != 0:
        # 非主进程只记录ERROR级别日志
        logging.getLogger().setLevel(logging.ERROR)
        
        # 禁用外部日志工具
        if HAS_WANDB:
            os.environ["WANDB_DISABLED"] = "true"
    
    return rank == 0  # 返回是否为主进程


# 导出主要类和函数
__all__ = [
    'ExperimentLogger',
    'ProgressTracker', 
    'setup_distributed_logging'
]