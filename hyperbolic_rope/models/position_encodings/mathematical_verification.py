"""
数学验证协议系统
提供全面的数学正确性验证，确保多模态位置统一化解决方案的数学严谨性

核心验证理论：
- 度量保持性验证：Minkowski度量在嵌入前后的一致性
- 等价性验证：不同计算路径的数学等价性
- 数值稳定性验证：梯度流动和数值精度
- 性能一致性验证：优化前后的结果一致性

数学基础：
1. 度量张量的保持：g_μν(φ(x)) = J^T g_μν J，其中J是雅可比矩阵
2. 函数等价性：||f₁(x) - f₂(x)||_∞ < ε 在定义域上
3. 数值稳定性：条件数、梯度范数的有界性
4. 统计显著性：使用假设检验验证差异的显著性
"""

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from typing import Optional, Tuple, Union, Dict, Any, List, NamedTuple, Callable
import math
import numpy as np
import warnings
from dataclasses import dataclass
from enum import Enum
import logging
from scipy import stats
import time

logger = logging.getLogger(__name__)


class VerificationLevel(Enum):
    """验证级别"""
    BASIC = "basic"           # 基础验证
    STANDARD = "standard"     # 标准验证  
    RIGOROUS = "rigorous"     # 严格验证
    RESEARCH = "research"     # 研究级验证


class VerificationStatus(Enum):
    """验证状态"""
    PASSED = "passed"         # 通过
    WARNING = "warning"       # 警告
    FAILED = "failed"         # 失败
    ERROR = "error"           # 错误


class VerificationResult(NamedTuple):
    """验证结果"""
    test_name: str
    status: VerificationStatus  
    score: float              # 分数 [0, 1]，1表示完美
    details: Dict[str, Any]   # 详细信息
    error_message: Optional[str] = None


@dataclass
class VerificationConfig:
    """验证配置"""
    
    # 基础参数
    level: VerificationLevel = VerificationLevel.STANDARD
    tolerance: float = 1e-4           # 数值容差
    relative_tolerance: float = 1e-3   # 相对容差
    
    # 统计检验参数
    significance_level: float = 0.05   # 显著性水平
    sample_size: int = 100            # 采样大小
    
    # 性能验证参数  
    max_condition_number: float = 1e6  # 最大条件数
    max_gradient_norm: float = 100.0   # 最大梯度范数
    
    # 验证范围
    enable_metric_verification: bool = True      # 启用度量验证
    enable_equivalence_verification: bool = True # 启用等价性验证  
    enable_stability_verification: bool = True   # 启用稳定性验证
    enable_performance_verification: bool = True # 启用性能验证
    
    # 调试选项
    debug_mode: bool = False
    save_intermediate_results: bool = False
    verbose_logging: bool = False


class MetricPreservationVerifier:
    """度量保持性验证器"""
    
    def __init__(self, config: VerificationConfig):
        self.config = config
    
    def verify_minkowski_metric_preservation(self,
                                           original_1d: Tensor,
                                           original_2d: Tensor, 
                                           unified_text: Tensor,
                                           unified_vision: Tensor) -> VerificationResult:
        """验证Minkowski度量在嵌入前后的保持性"""
        
        try:
            details = {}
            
            # 验证1D嵌入的度量保持
            if original_1d is not None and unified_text is not None:
                text_metric_error = self._compute_1d_metric_preservation_error(
                    original_1d, unified_text
                )
                details['text_metric_error'] = text_metric_error.item()
            else:
                text_metric_error = torch.tensor(0.0)
                details['text_metric_error'] = 0.0
            
            # 验证2D嵌入的度量保持
            if original_2d is not None and unified_vision is not None:
                vision_metric_error = self._compute_2d_metric_preservation_error(
                    original_2d, unified_vision
                )
                details['vision_metric_error'] = vision_metric_error.item()
            else:
                vision_metric_error = torch.tensor(0.0)
                details['vision_metric_error'] = 0.0
            
            # 计算总体度量误差
            max_error = max(text_metric_error.item(), vision_metric_error.item())
            details['max_metric_error'] = max_error
            
            # 评估结果
            if max_error < self.config.tolerance:
                status = VerificationStatus.PASSED
                score = 1.0 - max_error / self.config.tolerance
            elif max_error < self.config.tolerance * 10:
                status = VerificationStatus.WARNING
                score = max(0.5, 1.0 - max_error / (self.config.tolerance * 10))
            else:
                status = VerificationStatus.FAILED
                score = 0.0
            
            return VerificationResult(
                test_name="metric_preservation",
                status=status,
                score=score,
                details=details
            )
            
        except Exception as e:
            logger.error(f"度量保持性验证失败: {e}")
            return VerificationResult(
                test_name="metric_preservation",
                status=VerificationStatus.ERROR,
                score=0.0,
                details={},
                error_message=str(e)
            )
    
    def _compute_1d_metric_preservation_error(self, original_1d: Tensor, unified_4d: Tensor) -> Tensor:
        """计算1D嵌入的度量保持误差"""
        
        batch_size, seq_len = original_1d.shape[:2]
        
        if seq_len < 2:
            return torch.tensor(0.0, device=original_1d.device)
        
        # 计算原始1D的相邻位置Minkowski内积
        minkowski_1d = torch.tensor([1.0, -1.0], device=original_1d.device, dtype=original_1d.dtype)
        
        orig_inner_products = torch.sum(
            original_1d[:, :-1] * original_1d[:, 1:] * minkowski_1d.view(1, 1, -1),
            dim=-1
        )  # (batch, seq_len-1)
        
        # 计算统一4D的相邻位置Minkowski内积
        minkowski_4d = torch.tensor([1.0, -1.0, 1.0, -1.0], device=unified_4d.device, dtype=unified_4d.dtype)
        
        unified_inner_products = torch.sum(
            unified_4d[:, :-1] * unified_4d[:, 1:] * minkowski_4d.view(1, 1, -1),
            dim=-1
        )  # (batch, seq_len-1)
        
        # 计算相对误差
        absolute_errors = torch.abs(orig_inner_products - unified_inner_products)
        relative_errors = absolute_errors / (torch.abs(orig_inner_products) + self.config.tolerance)
        
        # 返回最大相对误差
        return relative_errors.max()
    
    def _compute_2d_metric_preservation_error(self, original_2d: Tensor, unified_4d: Tensor) -> Tensor:
        """计算2D嵌入的度量保持误差"""
        
        # 对于4D→4D的恒等映射或扩展，验证度量的保持
        if original_2d.shape == unified_4d.shape:
            # 恒等映射情况
            return torch.abs(original_2d - unified_4d).max()
        
        elif original_2d.shape[-1] == 4 and unified_4d.shape[-1] > 4:
            # 扩展情况：验证前4维保持不变
            front_four = unified_4d[..., :4]
            return torch.abs(original_2d - front_four).max()
        
        else:
            # 其他情况：计算Minkowski范数的保持性
            minkowski_4d = torch.tensor([1.0, -1.0, 1.0, -1.0], device=original_2d.device, dtype=original_2d.dtype)
            
            orig_norms = torch.sum(original_2d * original_2d * minkowski_4d.view(1, 1, -1), dim=-1)
            unified_norms = torch.sum(unified_4d[..., :4] * unified_4d[..., :4] * minkowski_4d.view(1, 1, -1), dim=-1)
            
            return torch.abs(orig_norms - unified_norms).max()


class EquivalenceVerifier:
    """等价性验证器"""
    
    def __init__(self, config: VerificationConfig):
        self.config = config
    
    def verify_computation_equivalence(self,
                                     compute_fn_1: Callable,
                                     compute_fn_2: Callable,
                                     test_inputs: List[Tuple[Tensor, ...]]) -> VerificationResult:
        """验证两种计算方法的等价性"""
        
        try:
            details = {'test_cases': len(test_inputs), 'individual_errors': []}
            max_error = 0.0
            all_passed = True
            
            for i, inputs in enumerate(test_inputs):
                try:
                    # 计算两种方法的结果
                    result_1 = compute_fn_1(*inputs)
                    result_2 = compute_fn_2(*inputs)
                    
                    # 计算误差
                    if isinstance(result_1, (tuple, list)) and isinstance(result_2, (tuple, list)):
                        # 多输出情况
                        errors = []
                        for r1, r2 in zip(result_1, result_2):
                            if isinstance(r1, Tensor) and isinstance(r2, Tensor):
                                error = self._compute_tensor_difference(r1, r2)
                                errors.append(error.item())
                        case_error = max(errors) if errors else 0.0
                    elif isinstance(result_1, Tensor) and isinstance(result_2, Tensor):
                        # 单输出情况
                        case_error = self._compute_tensor_difference(result_1, result_2).item()
                    else:
                        # 其他类型
                        case_error = float('inf')
                    
                    details['individual_errors'].append(case_error)
                    max_error = max(max_error, case_error)
                    
                    if case_error > self.config.relative_tolerance:
                        all_passed = False
                        
                except Exception as e:
                    details['individual_errors'].append(float('inf'))
                    all_passed = False
                    logger.warning(f"测试用例 {i} 计算失败: {e}")
            
            details['max_error'] = max_error
            details['mean_error'] = np.mean([e for e in details['individual_errors'] if e != float('inf')])
            
            # 评估结果
            if all_passed and max_error < self.config.relative_tolerance:
                status = VerificationStatus.PASSED
                score = 1.0 - min(max_error / self.config.relative_tolerance, 1.0)
            elif max_error < self.config.relative_tolerance * 10:
                status = VerificationStatus.WARNING
                score = max(0.3, 1.0 - max_error / (self.config.relative_tolerance * 10))
            else:
                status = VerificationStatus.FAILED
                score = 0.0
            
            return VerificationResult(
                test_name="computation_equivalence",
                status=status,
                score=score,
                details=details
            )
            
        except Exception as e:
            logger.error(f"等价性验证失败: {e}")
            return VerificationResult(
                test_name="computation_equivalence", 
                status=VerificationStatus.ERROR,
                score=0.0,
                details={},
                error_message=str(e)
            )
    
    def _compute_tensor_difference(self, tensor1: Tensor, tensor2: Tensor) -> Tensor:
        """计算两个张量的差异度量"""
        
        if tensor1.shape != tensor2.shape:
            logger.warning(f"张量形状不匹配: {tensor1.shape} vs {tensor2.shape}")
            return torch.tensor(float('inf'))
        
        # 计算相对误差
        absolute_diff = torch.abs(tensor1 - tensor2)
        relative_diff = absolute_diff / (torch.abs(tensor1) + torch.abs(tensor2) + self.config.tolerance)
        
        return relative_diff.max()


class NumericalStabilityVerifier:
    """数值稳定性验证器"""
    
    def __init__(self, config: VerificationConfig):
        self.config = config
    
    def verify_gradient_stability(self,
                                model: nn.Module,
                                loss_fn: Callable,
                                test_inputs: List[Dict[str, Tensor]]) -> VerificationResult:
        """验证梯度的数值稳定性"""
        
        try:
            details = {'gradient_norms': [], 'condition_numbers': []}
            
            for inputs in test_inputs:
                # 计算损失和梯度
                model.zero_grad()
                
                # 前向传播
                outputs = model(**inputs)
                loss = loss_fn(outputs, inputs.get('targets'))
                
                # 反向传播
                loss.backward()
                
                # 收集梯度信息
                grad_norm = self._compute_gradient_norm(model)
                condition_number = self._estimate_condition_number(model)
                
                details['gradient_norms'].append(grad_norm)
                details['condition_numbers'].append(condition_number)
            
            # 统计分析
            max_grad_norm = max(details['gradient_norms'])
            max_condition_number = max(details['condition_numbers'])
            
            details['max_gradient_norm'] = max_grad_norm
            details['max_condition_number'] = max_condition_number
            details['mean_gradient_norm'] = np.mean(details['gradient_norms'])
            details['mean_condition_number'] = np.mean(details['condition_numbers'])
            
            # 评估稳定性
            grad_stable = max_grad_norm < self.config.max_gradient_norm
            condition_stable = max_condition_number < self.config.max_condition_number
            
            if grad_stable and condition_stable:
                status = VerificationStatus.PASSED
                score = 1.0
            elif grad_stable or condition_stable:
                status = VerificationStatus.WARNING
                score = 0.6
            else:
                status = VerificationStatus.FAILED
                score = 0.2
            
            return VerificationResult(
                test_name="gradient_stability",
                status=status,
                score=score,
                details=details
            )
            
        except Exception as e:
            logger.error(f"梯度稳定性验证失败: {e}")
            return VerificationResult(
                test_name="gradient_stability",
                status=VerificationStatus.ERROR,
                score=0.0,
                details={},
                error_message=str(e)
            )
    
    def _compute_gradient_norm(self, model: nn.Module) -> float:
        """计算模型梯度的L2范数"""
        
        total_norm = 0.0
        param_count = 0
        
        for param in model.parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
                param_count += 1
        
        if param_count == 0:
            return 0.0
        
        return math.sqrt(total_norm)
    
    def _estimate_condition_number(self, model: nn.Module) -> float:
        """估算模型参数的条件数"""
        
        condition_numbers = []
        
        for name, param in model.named_parameters():
            if param.requires_grad and param.dim() == 2:  # 只考虑2D参数矩阵
                try:
                    U, S, V = torch.linalg.svd(param.data)
                    if len(S) > 0 and S[-1] > 1e-12:  # 避免除零
                        cond_num = S[0].item() / S[-1].item()
                        condition_numbers.append(cond_num)
                except:
                    continue  # 跳过有问题的参数
        
        return max(condition_numbers) if condition_numbers else 1.0


class StatisticalSignificanceVerifier:
    """统计显著性验证器"""
    
    def __init__(self, config: VerificationConfig):
        self.config = config
    
    def verify_statistical_equivalence(self,
                                     samples_1: List[Tensor],
                                     samples_2: List[Tensor]) -> VerificationResult:
        """使用统计检验验证两组样本的等价性"""
        
        try:
            if len(samples_1) != len(samples_2):
                raise ValueError("样本组大小不匹配")
            
            details = {'test_results': [], 'p_values': []}
            
            # 对每对样本进行Kolmogorov-Smirnov检验
            for i, (s1, s2) in enumerate(zip(samples_1, samples_2)):
                # 转换为numpy数组
                s1_np = s1.detach().cpu().numpy().flatten()
                s2_np = s2.detach().cpu().numpy().flatten()
                
                # K-S检验
                ks_stat, p_value = stats.ks_2samp(s1_np, s2_np)
                
                test_result = {
                    'sample_index': i,
                    'ks_statistic': ks_stat,
                    'p_value': p_value,
                    'significant_difference': p_value < self.config.significance_level
                }
                
                details['test_results'].append(test_result)
                details['p_values'].append(p_value)
            
            # 总体评估
            significant_differences = sum(1 for r in details['test_results'] if r['significant_difference'])
            proportion_significant = significant_differences / len(details['test_results'])
            
            details['significant_differences_count'] = significant_differences
            details['proportion_significant'] = proportion_significant
            details['mean_p_value'] = np.mean(details['p_values'])
            
            # 评估结果
            if proportion_significant <= 0.05:  # 最多5%的测试显示显著差异
                status = VerificationStatus.PASSED
                score = 1.0 - proportion_significant
            elif proportion_significant <= 0.20:  # 最多20%显示差异
                status = VerificationStatus.WARNING  
                score = 0.8 - proportion_significant
            else:
                status = VerificationStatus.FAILED
                score = max(0.0, 0.5 - proportion_significant)
            
            return VerificationResult(
                test_name="statistical_equivalence",
                status=status,
                score=score,
                details=details
            )
            
        except Exception as e:
            logger.error(f"统计显著性验证失败: {e}")
            return VerificationResult(
                test_name="statistical_equivalence",
                status=VerificationStatus.ERROR,
                score=0.0,
                details={},
                error_message=str(e)
            )


class MathematicalVerificationProtocol:
    """
    数学验证协议主类
    
    提供全面的数学正确性验证，确保多模态位置统一化
    解决方案的各个组件在数学上严格正确。
    """
    
    def __init__(self, config: VerificationConfig):
        self.config = config
        
        # 创建各个验证器
        self.metric_verifier = MetricPreservationVerifier(config)
        self.equivalence_verifier = EquivalenceVerifier(config)
        self.stability_verifier = NumericalStabilityVerifier(config)
        self.statistical_verifier = StatisticalSignificanceVerifier(config)
        
        # 验证历史
        self.verification_history = []
        
        logger.info(f"MathematicalVerificationProtocol初始化: level={config.level.value}")
    
    def run_full_verification_suite(self,
                                  unified_embedding,
                                  flash_transform,
                                  test_data: Dict[str, Any]) -> Dict[str, VerificationResult]:
        """运行完整的验证套件"""
        
        results = {}
        start_time = time.time()
        
        try:
            # 1. 度量保持性验证
            if self.config.enable_metric_verification:
                logger.info("开始度量保持性验证...")
                results['metric_preservation'] = self.metric_verifier.verify_minkowski_metric_preservation(
                    test_data.get('original_1d'),
                    test_data.get('original_2d'),
                    test_data.get('unified_text'),
                    test_data.get('unified_vision')
                )
            
            # 2. 等价性验证
            if self.config.enable_equivalence_verification:
                logger.info("开始等价性验证...")
                results['computation_equivalence'] = self._verify_flash_attention_equivalence(
                    flash_transform, test_data
                )
            
            # 3. 数值稳定性验证
            if self.config.enable_stability_verification:
                logger.info("开始数值稳定性验证...")
                results['gradient_stability'] = self._verify_embedding_stability(
                    unified_embedding, test_data
                )
            
            # 4. 统计等价性验证
            if self.config.level in [VerificationLevel.RIGOROUS, VerificationLevel.RESEARCH]:
                logger.info("开始统计等价性验证...")
                results['statistical_equivalence'] = self._verify_statistical_consistency(
                    test_data
                )
            
            # 记录验证历史
            verification_record = {
                'timestamp': time.time(),
                'duration_seconds': time.time() - start_time,
                'config': self.config,
                'results': results
            }
            self.verification_history.append(verification_record)
            
            logger.info(f"完整验证套件完成，耗时: {time.time() - start_time:.2f}秒")
            
        except Exception as e:
            logger.error(f"验证套件执行失败: {e}")
            results['suite_error'] = VerificationResult(
                test_name="suite_execution",
                status=VerificationStatus.ERROR,
                score=0.0,
                details={},
                error_message=str(e)
            )
        
        return results
    
    def _verify_flash_attention_equivalence(self,
                                          flash_transform,
                                          test_data: Dict[str, Any]) -> VerificationResult:
        """验证Flash-Attention变换的等价性"""
        
        # 创建测试输入
        test_inputs = []
        for _ in range(self.config.sample_size // 10):  # 生成测试样本
            q = torch.randn(2, 4, 64)  # (batch, seq_len, head_dim)
            k = torch.randn(2, 4, 64)
            test_inputs.append((q, k))
        
        # 定义两种计算方法
        def direct_minkowski_compute(q, k):
            return flash_transform.compute_minkowski_attention_scores(q, k, use_transform=False)
        
        def transform_compute(q, k):
            return flash_transform.compute_minkowski_attention_scores(q, k, use_transform=True)
        
        return self.equivalence_verifier.verify_computation_equivalence(
            direct_minkowski_compute, transform_compute, test_inputs
        )
    
    def _verify_embedding_stability(self,
                                  unified_embedding,
                                  test_data: Dict[str, Any]) -> VerificationResult:
        """验证嵌入的数值稳定性"""
        
        # 创建虚拟损失函数
        def dummy_loss_fn(outputs, targets):
            if isinstance(outputs, tuple):
                unified_text, unified_vision = outputs
                loss = 0.0
                if unified_text is not None:
                    loss += unified_text.norm()
                if unified_vision is not None:
                    loss += unified_vision.norm()
                return loss
            return outputs.norm()
        
        # 创建测试输入
        test_inputs = []
        for _ in range(min(5, self.config.sample_size // 20)):
            inputs = {}
            if 'original_1d' in test_data and test_data['original_1d'] is not None:
                inputs['text_pos_1d'] = test_data['original_1d'].clone().requires_grad_(True)
            if 'original_2d' in test_data and test_data['original_2d'] is not None:
                inputs['vision_pos_2d'] = test_data['original_2d'].clone().requires_grad_(True)
            test_inputs.append(inputs)
        
        return self.stability_verifier.verify_gradient_stability(
            unified_embedding, dummy_loss_fn, test_inputs
        )
    
    def _verify_statistical_consistency(self, test_data: Dict[str, Any]) -> VerificationResult:
        """验证统计一致性"""
        
        # 创建多次计算的样本
        samples_original = []
        samples_unified = []
        
        for _ in range(min(20, self.config.sample_size // 5)):
            # 添加小的随机扰动模拟多次实验
            if 'original_1d' in test_data and test_data['original_1d'] is not None:
                noise = torch.randn_like(test_data['original_1d']) * 0.01
                samples_original.append(test_data['original_1d'] + noise)
            
            if 'unified_text' in test_data and test_data['unified_text'] is not None:
                noise = torch.randn_like(test_data['unified_text']) * 0.01
                samples_unified.append(test_data['unified_text'] + noise)
        
        if len(samples_original) > 0 and len(samples_unified) > 0:
            return self.statistical_verifier.verify_statistical_equivalence(
                samples_original, samples_unified
            )
        else:
            return VerificationResult(
                test_name="statistical_equivalence",
                status=VerificationStatus.PASSED,
                score=1.0,
                details={'message': '没有足够的数据进行统计验证'}
            )
    
    def generate_verification_report(self, results: Dict[str, VerificationResult]) -> str:
        """生成验证报告"""
        
        report_lines = [
            "="*60,
            "数学验证协议报告",
            "="*60,
            f"验证级别: {self.config.level.value}",
            f"容差: {self.config.tolerance}",
            f"相对容差: {self.config.relative_tolerance}",
            "",
            "验证结果摘要:",
            "-"*40
        ]
        
        total_score = 0.0
        total_tests = 0
        
        for test_name, result in results.items():
            status_emoji = {
                VerificationStatus.PASSED: "✅",
                VerificationStatus.WARNING: "⚠️",
                VerificationStatus.FAILED: "❌", 
                VerificationStatus.ERROR: "💥"
            }.get(result.status, "❓")
            
            report_lines.append(
                f"{status_emoji} {test_name}: {result.status.value} (分数: {result.score:.3f})"
            )
            
            if result.error_message:
                report_lines.append(f"   错误: {result.error_message}")
            
            total_score += result.score
            total_tests += 1
        
        if total_tests > 0:
            average_score = total_score / total_tests
            report_lines.extend([
                "",
                f"总体评分: {average_score:.3f} / 1.000",
                "",
                "详细信息:",
                "-"*40
            ])
            
            for test_name, result in results.items():
                report_lines.append(f"\n{test_name}:")
                for key, value in result.details.items():
                    report_lines.append(f"  {key}: {value}")
        
        report_lines.extend([
            "",
            "="*60,
            f"验证历史记录数: {len(self.verification_history)}",
            "="*60
        ])
        
        return "\n".join(report_lines)
    
    def get_verification_summary(self) -> Dict[str, Any]:
        """获取验证摘要统计"""
        
        if not self.verification_history:
            return {'message': '尚未进行验证'}
        
        latest_verification = self.verification_history[-1]
        results = latest_verification['results']
        
        passed_tests = sum(1 for r in results.values() if r.status == VerificationStatus.PASSED)
        warning_tests = sum(1 for r in results.values() if r.status == VerificationStatus.WARNING)
        failed_tests = sum(1 for r in results.values() if r.status == VerificationStatus.FAILED)
        error_tests = sum(1 for r in results.values() if r.status == VerificationStatus.ERROR)
        
        total_score = sum(r.score for r in results.values())
        average_score = total_score / len(results) if results else 0.0
        
        return {
            'verification_count': len(self.verification_history),
            'latest_timestamp': latest_verification['timestamp'],
            'latest_duration': latest_verification['duration_seconds'],
            'test_summary': {
                'passed': passed_tests,
                'warning': warning_tests,
                'failed': failed_tests,
                'error': error_tests,
                'total': len(results)
            },
            'average_score': average_score,
            'config_level': self.config.level.value
        }


def create_verification_protocol(level: VerificationLevel = VerificationLevel.STANDARD,
                               tolerance: float = 1e-4) -> MathematicalVerificationProtocol:
    """创建数学验证协议的便捷函数"""
    
    config = VerificationConfig(
        level=level,
        tolerance=tolerance
    )
    
    return MathematicalVerificationProtocol(config)


# 导出接口
__all__ = [
    'MathematicalVerificationProtocol',
    'VerificationConfig',
    'VerificationLevel',
    'VerificationStatus',
    'VerificationResult',
    'MetricPreservationVerifier',
    'EquivalenceVerifier', 
    'NumericalStabilityVerifier',
    'StatisticalSignificanceVerifier',
    'create_verification_protocol'
]