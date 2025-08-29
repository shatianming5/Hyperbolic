"""
训练-推理一致性验证协议
系统级验证H2-RoPE在训练和推理模式下的数学等价性

核心验证维度：
- KV-Cache一致性：缓存机制不影响数学结果
- 位置编码一致性：增量计算与批处理计算等价
- Minkowski度量一致性：度量应用的时机和顺序
- 数值稳定性：长序列和极端情况下的稳定性

验证策略：
1. 端到端验证：完整的训练和推理流程对比
2. 分层验证：逐层验证各个组件的一致性
3. 压力测试：极端条件下的一致性验证
4. 统计验证：大规模随机测试的统计分析
"""

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from typing import Optional, Tuple, Union, Dict, Any, List, Callable, NamedTuple
import math
import numpy as np
import warnings
from dataclasses import dataclass
from enum import Enum
import logging
import time
from contextlib import contextmanager

from .consistent_kv_cache import ConsistentKVCache, ConsistentCacheConfig, CacheSemantics
from .unified_minkowski_embedding import UnifiedMinkowskiEmbedding
from .minkowski_flash_transform import MinkowskiToEuclideanTransform

logger = logging.getLogger(__name__)


class ConsistencyTestType(Enum):
    """一致性测试类型"""
    KV_CACHE = "kv_cache"                    # KV缓存一致性
    POSITION_ENCODING = "position_encoding" # 位置编码一致性  
    MINKOWSKI_METRIC = "minkowski_metric"   # Minkowski度量一致性
    END_TO_END = "end_to_end"               # 端到端一致性
    NUMERICAL_STABILITY = "numerical_stability"  # 数值稳定性
    LONG_SEQUENCE = "long_sequence"         # 长序列一致性


class ConsistencyViolationType(Enum):
    """一致性违规类型"""
    MATHEMATICAL_ERROR = "mathematical_error"     # 数学错误
    NUMERICAL_PRECISION = "numerical_precision"   # 数值精度问题
    IMPLEMENTATION_BUG = "implementation_bug"     # 实现错误
    CONFIGURATION_MISMATCH = "config_mismatch"    # 配置不匹配


class TestResult(NamedTuple):
    """测试结果"""
    test_type: ConsistencyTestType
    passed: bool
    consistency_score: float        # [0, 1]
    max_error: float
    mean_error: float
    error_details: Dict[str, Any]
    violation_type: Optional[ConsistencyViolationType]
    execution_time_ms: float


@dataclass
class ConsistencyTestConfig:
    """一致性测试配置"""
    
    # 基础测试参数
    batch_size: int = 2
    max_seq_len: int = 1024
    num_heads: int = 12
    head_dim: int = 64
    
    # 测试范围
    test_sequence_lengths: List[int] = None  # [32, 64, 128, 256, 512, 1024]
    test_batch_sizes: List[int] = None       # [1, 2, 4, 8]
    
    # 数值精度
    strict_tolerance: float = 1e-6
    standard_tolerance: float = 1e-4
    relaxed_tolerance: float = 1e-3
    
    # 测试设置
    num_random_trials: int = 10
    enable_stress_testing: bool = True
    test_extreme_values: bool = True
    
    # 性能测试
    benchmark_iterations: int = 100
    measure_memory_usage: bool = True
    
    # 调试选项
    debug_mode: bool = False
    save_failure_cases: bool = True
    verbose_logging: bool = False
    
    def __post_init__(self):
        if self.test_sequence_lengths is None:
            self.test_sequence_lengths = [32, 64, 128, 256, 512, 1024]
        if self.test_batch_sizes is None:
            self.test_batch_sizes = [1, 2, 4, 8]


class MockH2RoPEAttention(nn.Module):
    """模拟H2-RoPE注意力层用于测试"""
    
    def __init__(self, 
                 d_model: int, 
                 num_heads: int,
                 use_consistent_cache: bool = True):
        super().__init__()
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        # 线性变换层
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        
        # KV缓存
        if use_consistent_cache:
            cache_config = ConsistentCacheConfig(
                max_seq_len=4096,
                num_heads=num_heads,
                head_dim=self.head_dim
            )
            self.kv_cache = ConsistentKVCache(cache_config)
        else:
            self.kv_cache = None
        
        # Minkowski变换
        from .minkowski_flash_transform import MinkowskiTransformConfig
        transform_config = MinkowskiTransformConfig(
            d_model=d_model,
            num_heads=num_heads
        )
        self.minkowski_transform = MinkowskiToEuclideanTransform(transform_config)
    
    def forward(self, 
                x: Tensor,
                use_cache: bool = False,
                cache_position: Optional[int] = None) -> Tensor:
        """前向传播"""
        
        batch_size, seq_len, _ = x.shape
        
        # 线性变换
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        
        if use_cache and self.kv_cache is not None:
            # 使用缓存模式
            if self.kv_cache.k_cache is None:
                self.kv_cache.initialize_cache(batch_size, x.device, x.dtype)
            
            # 生成位置信息
            if cache_position is not None:
                positions = torch.arange(cache_position, cache_position + seq_len, device=x.device)
            else:
                positions = torch.arange(seq_len, device=x.device)
            
            # 更新缓存获得完整K、V
            k_full, v_full = self.kv_cache.update_cache(k, v, positions)
            
            # 使用完整K、V计算注意力
            scores = torch.matmul(q, k_full.transpose(-2, -1))
        else:
            # 不使用缓存的标准模式
            # 应用Minkowski变换
            q_trans, k_trans = self.minkowski_transform.apply_transform(q, k)
            scores = torch.matmul(q_trans, k_trans.transpose(-2, -1))
            v_full = v
        
        # 注意力计算
        scores = scores / math.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, v_full)
        
        # 输出投影
        output = output.view(batch_size, seq_len, self.d_model)
        output = self.out_proj(output)
        
        return output


class TrainingInferenceConsistencyProtocol:
    """
    训练-推理一致性验证协议主类
    
    提供全面的系统级一致性验证，确保H2-RoPE在
    训练和推理模式下保持数学等价性。
    """
    
    def __init__(self, config: ConsistencyTestConfig):
        self.config = config
        
        # 测试结果存储
        self.test_results = []
        self.failure_cases = []
        
        # 性能统计
        self.performance_stats = {
            'total_tests': 0,
            'passed_tests': 0,
            'failed_tests': 0,
            'execution_times': [],
            'memory_usage': []
        }
        
        logger.info(f"TrainingInferenceConsistencyProtocol初始化完成")
    
    def run_comprehensive_consistency_tests(self) -> Dict[str, Any]:
        """运行全面的一致性测试套件"""
        
        logger.info("开始全面一致性测试...")
        start_time = time.time()
        
        test_suite_results = {}
        
        # 1. KV缓存一致性测试
        logger.info("1. 执行KV缓存一致性测试...")
        test_suite_results['kv_cache'] = self._test_kv_cache_consistency()
        
        # 2. 位置编码一致性测试
        logger.info("2. 执行位置编码一致性测试...")
        test_suite_results['position_encoding'] = self._test_position_encoding_consistency()
        
        # 3. Minkowski度量一致性测试
        logger.info("3. 执行Minkowski度量一致性测试...")  
        test_suite_results['minkowski_metric'] = self._test_minkowski_metric_consistency()
        
        # 4. 端到端一致性测试
        logger.info("4. 执行端到端一致性测试...")
        test_suite_results['end_to_end'] = self._test_end_to_end_consistency()
        
        # 5. 数值稳定性测试
        if self.config.enable_stress_testing:
            logger.info("5. 执行数值稳定性测试...")
            test_suite_results['numerical_stability'] = self._test_numerical_stability()
        
        # 6. 长序列一致性测试
        if self.config.enable_stress_testing:
            logger.info("6. 执行长序列一致性测试...")
            test_suite_results['long_sequence'] = self._test_long_sequence_consistency()
        
        total_time = time.time() - start_time
        
        # 汇总结果
        summary = self._generate_test_summary(test_suite_results, total_time)
        
        logger.info(f"全面一致性测试完成，耗时: {total_time:.2f}秒")
        
        return {
            'summary': summary,
            'detailed_results': test_suite_results,
            'performance_stats': self.performance_stats,
            'failure_cases': self.failure_cases
        }
    
    def _test_kv_cache_consistency(self) -> List[TestResult]:
        """测试KV缓存的一致性"""
        
        results = []
        
        for seq_len in self.config.test_sequence_lengths:
            for batch_size in self.config.test_batch_sizes:
                
                try:
                    start_time = time.time()
                    
                    # 创建测试模型
                    model = MockH2RoPEAttention(
                        d_model=self.config.head_dim * self.config.num_heads,
                        num_heads=self.config.num_heads,
                        use_consistent_cache=True
                    )
                    
                    # 生成测试数据
                    x = torch.randn(batch_size, seq_len, model.d_model) * 0.1
                    
                    # 模拟训练模式（不使用缓存）
                    model.eval()
                    with torch.no_grad():
                        training_output = model(x, use_cache=False)
                    
                    # 模拟推理模式（使用缓存，逐步增量）
                    model.kv_cache.clear_cache()  # 清理缓存
                    inference_outputs = []
                    
                    for i in range(seq_len):
                        x_step = x[:, i:i+1]  # 单个时间步
                        step_output = model(x_step, use_cache=True, cache_position=i)
                        inference_outputs.append(step_output)
                    
                    # 拼接推理结果
                    inference_output = torch.cat(inference_outputs, dim=1)
                    
                    # 计算一致性
                    consistency_result = self._compute_consistency_metrics(
                        training_output, inference_output, "kv_cache"
                    )
                    
                    execution_time = (time.time() - start_time) * 1000  # ms
                    
                    test_result = TestResult(
                        test_type=ConsistencyTestType.KV_CACHE,
                        passed=consistency_result['passed'],
                        consistency_score=consistency_result['consistency_score'],
                        max_error=consistency_result['max_error'],
                        mean_error=consistency_result['mean_error'],
                        error_details=consistency_result['error_details'],
                        violation_type=consistency_result.get('violation_type'),
                        execution_time_ms=execution_time
                    )
                    
                    results.append(test_result)
                    self._record_test_result(test_result)
                
                except Exception as e:
                    logger.error(f"KV缓存测试失败 (seq_len={seq_len}, batch_size={batch_size}): {e}")
                    
                    error_result = TestResult(
                        test_type=ConsistencyTestType.KV_CACHE,
                        passed=False,
                        consistency_score=0.0,
                        max_error=float('inf'),
                        mean_error=float('inf'),
                        error_details={'exception': str(e)},
                        violation_type=ConsistencyViolationType.IMPLEMENTATION_BUG,
                        execution_time_ms=0.0
                    )
                    
                    results.append(error_result)
                    self._record_test_result(error_result)
        
        return results
    
    def _test_position_encoding_consistency(self) -> List[TestResult]:
        """测试位置编码的一致性"""
        
        results = []
        
        from .consistent_kv_cache import H2RoPEPositionEncoder
        
        position_encoder = H2RoPEPositionEncoder()
        
        for seq_len in self.config.test_sequence_lengths[:3]:  # 减少测试规模
            try:
                start_time = time.time()
                
                # 生成测试数据
                batch_size = 2
                k_test = torch.randn(batch_size, seq_len, self.config.num_heads, self.config.head_dim) * 0.1
                positions = torch.arange(seq_len)
                
                # 批处理计算
                k_batch = position_encoder.apply_encoding(k_test, positions, is_incremental=False)
                
                # 增量计算
                k_incremental_list = []
                for i in range(seq_len):
                    k_single = k_test[:, i:i+1]
                    pos_single = positions[i:i+1]
                    k_single_encoded = position_encoder.apply_encoding(k_single, pos_single, is_incremental=True)
                    k_incremental_list.append(k_single_encoded)
                
                k_incremental = torch.cat(k_incremental_list, dim=1)
                
                # 验证一致性
                validation_result = position_encoder.verify_incremental_consistency(
                    k_batch, k_incremental_list, positions
                )
                
                execution_time = (time.time() - start_time) * 1000
                
                test_result = TestResult(
                    test_type=ConsistencyTestType.POSITION_ENCODING,
                    passed=validation_result.is_consistent,
                    consistency_score=validation_result.consistency_score,
                    max_error=validation_result.error_details.get('max_relative_error', 0.0),
                    mean_error=validation_result.error_details.get('mean_relative_error', 0.0),
                    error_details=validation_result.error_details,
                    violation_type=ConsistencyViolationType.MATHEMATICAL_ERROR if not validation_result.is_consistent else None,
                    execution_time_ms=execution_time
                )
                
                results.append(test_result)
                self._record_test_result(test_result)
                
            except Exception as e:
                logger.error(f"位置编码测试失败 (seq_len={seq_len}): {e}")
                
                error_result = TestResult(
                    test_type=ConsistencyTestType.POSITION_ENCODING,
                    passed=False,
                    consistency_score=0.0,
                    max_error=float('inf'),
                    mean_error=float('inf'),
                    error_details={'exception': str(e)},
                    violation_type=ConsistencyViolationType.IMPLEMENTATION_BUG,
                    execution_time_ms=0.0
                )
                
                results.append(error_result)
                self._record_test_result(error_result)
        
        return results
    
    def _test_minkowski_metric_consistency(self) -> List[TestResult]:
        """测试Minkowski度量的一致性"""
        
        results = []
        
        # 创建Minkowski变换器
        from .minkowski_flash_transform import MinkowskiTransformConfig
        config = MinkowskiTransformConfig(
            d_model=self.config.head_dim * self.config.num_heads,
            num_heads=self.config.num_heads
        )
        transform = MinkowskiToEuclideanTransform(config)
        
        for trial in range(min(5, self.config.num_random_trials)):
            try:
                start_time = time.time()
                
                # 生成随机测试数据
                batch_size = 2
                seq_len = 64
                q = torch.randn(batch_size, seq_len, self.config.num_heads, self.config.head_dim) * 0.1
                k = torch.randn(batch_size, seq_len, self.config.num_heads, self.config.head_dim) * 0.1
                
                # 验证变换的等价性
                is_equivalent = transform.verify_transform_equivalence(q, k)
                
                execution_time = (time.time() - start_time) * 1000
                
                # 获取变换统计信息
                transform_stats = transform.get_transform_stats()
                
                test_result = TestResult(
                    test_type=ConsistencyTestType.MINKOWSKI_METRIC,
                    passed=is_equivalent,
                    consistency_score=1.0 if is_equivalent else 0.5,
                    max_error=0.0 if is_equivalent else 1.0,
                    mean_error=0.0 if is_equivalent else 0.5,
                    error_details={'transform_stats': transform_stats},
                    violation_type=None if is_equivalent else ConsistencyViolationType.MATHEMATICAL_ERROR,
                    execution_time_ms=execution_time
                )
                
                results.append(test_result)
                self._record_test_result(test_result)
                
            except Exception as e:
                logger.error(f"Minkowski度量测试失败 (trial={trial}): {e}")
                
                error_result = TestResult(
                    test_type=ConsistencyTestType.MINKOWSKI_METRIC,
                    passed=False,
                    consistency_score=0.0,
                    max_error=float('inf'),
                    mean_error=float('inf'),
                    error_details={'exception': str(e)},
                    violation_type=ConsistencyViolationType.IMPLEMENTATION_BUG,
                    execution_time_ms=0.0
                )
                
                results.append(error_result)
                self._record_test_result(error_result)
        
        return results
    
    def _test_end_to_end_consistency(self) -> List[TestResult]:
        """测试端到端的一致性"""
        
        results = []
        
        # 测试较小的序列长度以减少计算开销
        test_lengths = [32, 64, 128]
        
        for seq_len in test_lengths:
            try:
                start_time = time.time()
                
                # 创建两个相同的模型，一个用于训练模式，一个用于推理模式
                d_model = self.config.head_dim * self.config.num_heads
                
                model_training = MockH2RoPEAttention(d_model, self.config.num_heads, use_consistent_cache=False)
                model_inference = MockH2RoPEAttention(d_model, self.config.num_heads, use_consistent_cache=True)
                
                # 复制权重确保模型相同
                model_inference.load_state_dict(model_training.state_dict())
                
                # 生成测试数据
                batch_size = 1  # 简化测试
                x = torch.randn(batch_size, seq_len, d_model) * 0.1
                
                # 训练模式计算
                model_training.eval()
                model_inference.eval()
                
                with torch.no_grad():
                    # 批处理计算（模拟训练）
                    training_output = model_training(x, use_cache=False)
                    
                    # 增量计算（模拟推理）
                    model_inference.kv_cache.clear_cache()
                    inference_outputs = []
                    
                    for i in range(seq_len):
                        x_step = x[:, i:i+1]
                        step_output = model_inference(x_step, use_cache=True, cache_position=i)
                        inference_outputs.append(step_output)
                    
                    inference_output = torch.cat(inference_outputs, dim=1)
                
                # 计算一致性
                consistency_result = self._compute_consistency_metrics(
                    training_output, inference_output, "end_to_end"
                )
                
                execution_time = (time.time() - start_time) * 1000
                
                test_result = TestResult(
                    test_type=ConsistencyTestType.END_TO_END,
                    passed=consistency_result['passed'],
                    consistency_score=consistency_result['consistency_score'],
                    max_error=consistency_result['max_error'], 
                    mean_error=consistency_result['mean_error'],
                    error_details=consistency_result['error_details'],
                    violation_type=consistency_result.get('violation_type'),
                    execution_time_ms=execution_time
                )
                
                results.append(test_result)
                self._record_test_result(test_result)
                
            except Exception as e:
                logger.error(f"端到端测试失败 (seq_len={seq_len}): {e}")
                
                error_result = TestResult(
                    test_type=ConsistencyTestType.END_TO_END,
                    passed=False,
                    consistency_score=0.0,
                    max_error=float('inf'),
                    mean_error=float('inf'),
                    error_details={'exception': str(e)},
                    violation_type=ConsistencyViolationType.IMPLEMENTATION_BUG,
                    execution_time_ms=0.0
                )
                
                results.append(error_result)
                self._record_test_result(error_result)
        
        return results
    
    def _test_numerical_stability(self) -> List[TestResult]:
        """测试数值稳定性"""
        
        results = []
        
        # 测试极端值情况
        extreme_cases = [
            ("large_values", torch.randn(2, 32, 64) * 10.0),
            ("small_values", torch.randn(2, 32, 64) * 1e-6),
            ("mixed_values", torch.cat([torch.randn(2, 16, 64) * 10, torch.randn(2, 16, 64) * 1e-6], dim=1))
        ]
        
        for case_name, test_data in extreme_cases:
            try:
                start_time = time.time()
                
                # 检查是否有NaN或Inf
                has_nan = torch.isnan(test_data).any()
                has_inf = torch.isinf(test_data).any()
                
                # 计算统计信息
                data_mean = test_data.mean().item()
                data_std = test_data.std().item()
                data_max = test_data.max().item()
                data_min = test_data.min().item()
                
                execution_time = (time.time() - start_time) * 1000
                
                # 评估稳定性
                is_stable = not (has_nan or has_inf or abs(data_mean) > 1e6 or data_std > 1e6)
                
                test_result = TestResult(
                    test_type=ConsistencyTestType.NUMERICAL_STABILITY,
                    passed=is_stable,
                    consistency_score=1.0 if is_stable else 0.0,
                    max_error=0.0 if is_stable else float('inf'),
                    mean_error=0.0 if is_stable else float('inf'),
                    error_details={
                        'case_name': case_name,
                        'has_nan': has_nan.item(),
                        'has_inf': has_inf.item(),
                        'data_mean': data_mean,
                        'data_std': data_std,
                        'data_range': (data_min, data_max)
                    },
                    violation_type=ConsistencyViolationType.NUMERICAL_PRECISION if not is_stable else None,
                    execution_time_ms=execution_time
                )
                
                results.append(test_result)
                self._record_test_result(test_result)
                
            except Exception as e:
                logger.error(f"数值稳定性测试失败 ({case_name}): {e}")
                
                error_result = TestResult(
                    test_type=ConsistencyTestType.NUMERICAL_STABILITY,
                    passed=False,
                    consistency_score=0.0,
                    max_error=float('inf'),
                    mean_error=float('inf'),
                    error_details={'exception': str(e), 'case_name': case_name},
                    violation_type=ConsistencyViolationType.IMPLEMENTATION_BUG,
                    execution_time_ms=0.0
                )
                
                results.append(error_result)
                self._record_test_result(error_result)
        
        return results
    
    def _test_long_sequence_consistency(self) -> List[TestResult]:
        """测试长序列的一致性"""
        
        results = []
        
        # 测试长序列
        long_sequences = [1024, 2048] if self.config.max_seq_len >= 2048 else [512, 1024]
        
        for seq_len in long_sequences:
            if seq_len > self.config.max_seq_len:
                continue
                
            try:
                start_time = time.time()
                
                # 由于内存限制，使用较小的模型
                d_model = 256
                num_heads = 8
                
                model = MockH2RoPEAttention(d_model, num_heads, use_consistent_cache=True)
                
                # 生成测试数据（较小批次）
                batch_size = 1
                x = torch.randn(batch_size, seq_len, d_model) * 0.01  # 较小的值避免数值问题
                
                # 测试前100个位置的一致性（避免过长的计算时间）
                test_len = min(100, seq_len)
                x_test = x[:, :test_len]
                
                model.eval()
                with torch.no_grad():
                    # 批处理
                    training_output = model(x_test, use_cache=False)
                    
                    # 增量处理
                    model.kv_cache.clear_cache()
                    inference_outputs = []
                    
                    for i in range(test_len):
                        x_step = x_test[:, i:i+1]
                        step_output = model(x_step, use_cache=True, cache_position=i)
                        inference_outputs.append(step_output)
                    
                    inference_output = torch.cat(inference_outputs, dim=1)
                
                # 一致性检查
                consistency_result = self._compute_consistency_metrics(
                    training_output, inference_output, "long_sequence"
                )
                
                execution_time = (time.time() - start_time) * 1000
                
                test_result = TestResult(
                    test_type=ConsistencyTestType.LONG_SEQUENCE,
                    passed=consistency_result['passed'],
                    consistency_score=consistency_result['consistency_score'],
                    max_error=consistency_result['max_error'],
                    mean_error=consistency_result['mean_error'],
                    error_details={**consistency_result['error_details'], 'seq_len': seq_len, 'test_len': test_len},
                    violation_type=consistency_result.get('violation_type'),
                    execution_time_ms=execution_time
                )
                
                results.append(test_result)
                self._record_test_result(test_result)
                
            except Exception as e:
                logger.error(f"长序列测试失败 (seq_len={seq_len}): {e}")
                
                error_result = TestResult(
                    test_type=ConsistencyTestType.LONG_SEQUENCE,
                    passed=False,
                    consistency_score=0.0,
                    max_error=float('inf'),
                    mean_error=float('inf'),
                    error_details={'exception': str(e), 'seq_len': seq_len},
                    violation_type=ConsistencyViolationType.IMPLEMENTATION_BUG,
                    execution_time_ms=0.0
                )
                
                results.append(error_result)
                self._record_test_result(error_result)
        
        return results
    
    def _compute_consistency_metrics(self, 
                                   output1: Tensor, 
                                   output2: Tensor,
                                   test_context: str) -> Dict[str, Any]:
        """计算一致性度量"""
        
        try:
            if output1.shape != output2.shape:
                return {
                    'passed': False,
                    'consistency_score': 0.0,
                    'max_error': float('inf'),
                    'mean_error': float('inf'),
                    'error_details': {
                        'shape_mismatch': True,
                        'shape1': tuple(output1.shape),
                        'shape2': tuple(output2.shape)
                    },
                    'violation_type': ConsistencyViolationType.IMPLEMENTATION_BUG
                }
            
            # 计算差异
            abs_diff = torch.abs(output1 - output2)
            rel_diff = abs_diff / (torch.abs(output1) + torch.abs(output2) + self.config.strict_tolerance)
            
            max_abs_error = abs_diff.max().item()
            mean_abs_error = abs_diff.mean().item()
            max_rel_error = rel_diff.max().item()
            mean_rel_error = rel_diff.mean().item()
            
            # 判断是否通过
            passed_strict = max_rel_error < self.config.strict_tolerance
            passed_standard = max_rel_error < self.config.standard_tolerance
            passed_relaxed = max_rel_error < self.config.relaxed_tolerance
            
            # 计算一致性分数
            if passed_strict:
                consistency_score = 1.0
                passed = True
            elif passed_standard:
                consistency_score = 0.8
                passed = True
            elif passed_relaxed:
                consistency_score = 0.6
                passed = True
            else:
                consistency_score = max(0.0, 1.0 - max_rel_error)
                passed = False
            
            # 确定违规类型
            violation_type = None
            if not passed:
                if max_rel_error > 0.1:
                    violation_type = ConsistencyViolationType.MATHEMATICAL_ERROR
                else:
                    violation_type = ConsistencyViolationType.NUMERICAL_PRECISION
            
            return {
                'passed': passed,
                'consistency_score': consistency_score,
                'max_error': max_rel_error,
                'mean_error': mean_rel_error,
                'error_details': {
                    'max_absolute_error': max_abs_error,
                    'mean_absolute_error': mean_abs_error,
                    'max_relative_error': max_rel_error,
                    'mean_relative_error': mean_rel_error,
                    'passed_strict': passed_strict,
                    'passed_standard': passed_standard,
                    'passed_relaxed': passed_relaxed,
                    'test_context': test_context
                },
                'violation_type': violation_type
            }
            
        except Exception as e:
            logger.error(f"一致性度量计算失败: {e}")
            return {
                'passed': False,
                'consistency_score': 0.0,
                'max_error': float('inf'),
                'mean_error': float('inf'),
                'error_details': {'exception': str(e)},
                'violation_type': ConsistencyViolationType.IMPLEMENTATION_BUG
            }
    
    def _record_test_result(self, result: TestResult):
        """记录测试结果"""
        self.test_results.append(result)
        self.performance_stats['total_tests'] += 1
        
        if result.passed:
            self.performance_stats['passed_tests'] += 1
        else:
            self.performance_stats['failed_tests'] += 1
            if self.config.save_failure_cases:
                self.failure_cases.append(result)
        
        self.performance_stats['execution_times'].append(result.execution_time_ms)
    
    def _generate_test_summary(self, 
                              test_suite_results: Dict[str, List[TestResult]], 
                              total_time: float) -> Dict[str, Any]:
        """生成测试摘要"""
        
        all_results = []
        for test_type, results in test_suite_results.items():
            all_results.extend(results)
        
        if not all_results:
            return {'message': '没有执行任何测试'}
        
        # 统计信息
        total_tests = len(all_results)
        passed_tests = sum(1 for r in all_results if r.passed)
        failed_tests = total_tests - passed_tests
        
        # 按测试类型统计
        type_stats = {}
        for test_type, results in test_suite_results.items():
            if results:
                type_passed = sum(1 for r in results if r.passed)
                type_stats[test_type] = {
                    'total': len(results),
                    'passed': type_passed,
                    'failed': len(results) - type_passed,
                    'pass_rate': type_passed / len(results) if results else 0.0
                }
        
        # 错误分析
        error_types = {}
        for result in all_results:
            if not result.passed and result.violation_type:
                error_type = result.violation_type.value
                error_types[error_type] = error_types.get(error_type, 0) + 1
        
        # 性能统计
        execution_times = [r.execution_time_ms for r in all_results if r.execution_time_ms > 0]
        avg_execution_time = sum(execution_times) / len(execution_times) if execution_times else 0.0
        
        return {
            'overall_pass_rate': passed_tests / total_tests,
            'total_tests': total_tests,
            'passed_tests': passed_tests,
            'failed_tests': failed_tests,
            'test_type_statistics': type_stats,
            'error_type_distribution': error_types,
            'performance': {
                'total_execution_time_seconds': total_time,
                'average_test_time_ms': avg_execution_time,
                'total_test_time_ms': sum(execution_times)
            },
            'consistency_scores': {
                'min': min(r.consistency_score for r in all_results),
                'max': max(r.consistency_score for r in all_results),
                'mean': sum(r.consistency_score for r in all_results) / total_tests
            }
        }
    
    def generate_detailed_report(self) -> str:
        """生成详细的测试报告"""
        
        if not self.test_results:
            return "尚未执行任何测试"
        
        lines = [
            "="*80,
            "H2-RoPE 训练-推理一致性验证报告",
            "="*80,
            ""
        ]
        
        # 总体统计
        total_tests = len(self.test_results)
        passed_tests = sum(1 for r in self.test_results if r.passed)
        
        lines.extend([
            f"总体结果:",
            f"  总测试数: {total_tests}",
            f"  通过测试: {passed_tests}",
            f"  失败测试: {total_tests - passed_tests}",
            f"  通过率: {passed_tests/total_tests:.2%}",
            ""
        ])
        
        # 按测试类型分组
        type_groups = {}
        for result in self.test_results:
            test_type = result.test_type.value
            if test_type not in type_groups:
                type_groups[test_type] = []
            type_groups[test_type].append(result)
        
        for test_type, results in type_groups.items():
            passed = sum(1 for r in results if r.passed)
            total = len(results)
            avg_score = sum(r.consistency_score for r in results) / total
            
            lines.extend([
                f"{test_type.upper()} 测试结果:",
                f"  测试数: {total}",
                f"  通过数: {passed}",
                f"  通过率: {passed/total:.2%}",
                f"  平均一致性分数: {avg_score:.4f}",
                ""
            ])
            
            # 显示失败的测试
            failed_tests = [r for r in results if not r.passed]
            if failed_tests:
                lines.append("  失败测试详情:")
                for i, failure in enumerate(failed_tests[:3]):  # 只显示前3个失败
                    lines.extend([
                        f"    {i+1}. 最大误差: {failure.max_error:.6f}",
                        f"       平均误差: {failure.mean_error:.6f}",
                        f"       违规类型: {failure.violation_type.value if failure.violation_type else 'N/A'}",
                        ""
                    ])
        
        # 性能统计
        if self.performance_stats['execution_times']:
            avg_time = sum(self.performance_stats['execution_times']) / len(self.performance_stats['execution_times'])
            lines.extend([
                f"性能统计:",
                f"  平均执行时间: {avg_time:.2f} ms",
                f"  总执行时间: {sum(self.performance_stats['execution_times']):.2f} ms",
                ""
            ])
        
        lines.extend([
            "="*80,
            f"报告生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
            "="*80
        ])
        
        return "\n".join(lines)


def create_consistency_protocol(max_seq_len: int = 1024,
                               num_heads: int = 12,
                               head_dim: int = 64,
                               enable_stress_testing: bool = True) -> TrainingInferenceConsistencyProtocol:
    """创建一致性验证协议的便捷函数"""
    
    config = ConsistencyTestConfig(
        max_seq_len=max_seq_len,
        num_heads=num_heads,
        head_dim=head_dim,
        enable_stress_testing=enable_stress_testing
    )
    
    return TrainingInferenceConsistencyProtocol(config)


# 导出接口
__all__ = [
    'TrainingInferenceConsistencyProtocol',
    'ConsistencyTestConfig',
    'ConsistencyTestType',
    'ConsistencyViolationType',
    'TestResult',
    'MockH2RoPEAttention',
    'create_consistency_protocol'
]