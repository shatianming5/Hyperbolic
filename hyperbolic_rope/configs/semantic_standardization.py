"""
配置语义标准化系统
彻底解决配置参数在不同模块间语义不一致的复杂问题

设计目标：
1. 建立统一的参数语义标准
2. 提供标准化的语义转换函数
3. 自动检测和修复语义不一致
4. 确保跨模块配置理解一致
"""

import torch
import warnings
import logging
from typing import Dict, Any, List, Optional, Union, Callable, Tuple
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod
import math


class ParameterSemantics(Enum):
    """参数语义类型"""
    RATIO_H2ROPE = "ratio_h2rope"           # H2-RoPE在混合中的比例
    RATIO_ROPE = "ratio_rope"               # RoPE在混合中的比例  
    DECAY_RATE = "decay_rate"               # 衰减率（0-1）
    GROWTH_RATIO = "growth_ratio"           # 增长比例（>1）
    BASE_FREQUENCY = "base_frequency"       # 基础频率（如10000.0）
    MIN_FREQUENCY = "min_frequency"         # 最小频率（如1e-4）
    MAX_ALPHA = "max_alpha"                 # 最大双曲参数
    LAMBDA_WEIGHT = "lambda_weight"         # 混合权重λ


@dataclass
class ParameterDefinition:
    """参数定义"""
    name: str                              # 参数名称
    canonical_semantic: ParameterSemantics # 标准语义
    description: str                       # 详细描述
    valid_range: Tuple[float, float]      # 有效范围
    default_value: float                   # 默认值
    related_params: List[str] = field(default_factory=list)  # 相关参数


class SemanticConversionError(Exception):
    """语义转换异常"""
    pass


class ParameterRegistry:
    """参数注册表 - 统一的参数语义定义"""
    
    # 标准参数定义注册表
    PARAMETER_DEFINITIONS = {
        'text_hybrid_ratio': ParameterDefinition(
            name='text_hybrid_ratio',
            canonical_semantic=ParameterSemantics.RATIO_H2ROPE,
            description='H2-RoPE在文本混合RoPE中的权重比例。0.3表示30%使用H2-RoPE，70%使用RoPE',
            valid_range=(0.0, 1.0),
            default_value=0.3,
            related_params=['lambda_weight']
        ),
        
        'vision_hybrid_ratio': ParameterDefinition(
            name='vision_hybrid_ratio', 
            canonical_semantic=ParameterSemantics.RATIO_H2ROPE,
            description='H2-RoPE在视觉混合RoPE中的权重比例。0.3表示30%使用H2-RoPE，70%使用RoPE',
            valid_range=(0.0, 1.0),
            default_value=0.3,
            related_params=['lambda_weight']
        ),
        
        'frequency_decay_rate': ParameterDefinition(
            name='frequency_decay_rate',
            canonical_semantic=ParameterSemantics.DECAY_RATE,
            description='频率衰减率。0.8表示相邻头的频率按0.8倍衰减',
            valid_range=(0.01, 1.0),
            default_value=0.8,
            related_params=['freq_ratio']
        ),
        
        'base_frequency': ParameterDefinition(
            name='base_frequency',
            canonical_semantic=ParameterSemantics.BASE_FREQUENCY,
            description='RoPE基础频率，通常为10000.0',
            valid_range=(1.0, 100000.0),
            default_value=10000.0,
            related_params=['phi_min']
        ),
        
        'hyperbolic_alpha_max': ParameterDefinition(
            name='hyperbolic_alpha_max',
            canonical_semantic=ParameterSemantics.MAX_ALPHA,
            description='双曲函数的最大α参数，控制双曲特性强度',
            valid_range=(0.1, 20.0),
            default_value=8.0,
            related_params=[]
        )
    }
    
    @classmethod
    def get_definition(cls, param_name: str) -> Optional[ParameterDefinition]:
        """获取参数定义"""
        return cls.PARAMETER_DEFINITIONS.get(param_name)
    
    @classmethod
    def validate_parameter(cls, param_name: str, value: float) -> List[str]:
        """验证参数值"""
        warnings = []
        definition = cls.get_definition(param_name)
        
        if definition is None:
            warnings.append(f"未知参数: {param_name}")
            return warnings
        
        min_val, max_val = definition.valid_range
        if not (min_val <= value <= max_val):
            warnings.append(
                f"{param_name}值{value}超出有效范围[{min_val}, {max_val}]"
            )
        
        return warnings
    
    @classmethod
    def get_all_parameters(cls) -> Dict[str, ParameterDefinition]:
        """获取所有参数定义"""
        return cls.PARAMETER_DEFINITIONS.copy()


class SemanticConverter:
    """语义转换器 - 统一的语义转换逻辑"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.conversion_stats = {}
    
    def convert_h2rope_ratio_to_lambda(self, h2rope_ratio: float) -> float:
        """
        将H2-RoPE比例转换为混合权重λ
        
        标准语义：
        - h2rope_ratio: H2-RoPE在混合中的权重比例 [0, 1]
        - lambda: RoPE的权重，λ=1为纯RoPE，λ=0为纯H2-RoPE
        - 转换公式: λ = 1 - h2rope_ratio
        
        Args:
            h2rope_ratio: H2-RoPE权重比例
            
        Returns:
            lambda权重值
        """
        # 验证输入
        definition = ParameterRegistry.get_definition('text_hybrid_ratio')
        if definition:
            min_val, max_val = definition.valid_range
            if not (min_val <= h2rope_ratio <= max_val):
                warnings.warn(
                    f"h2rope_ratio({h2rope_ratio})超出范围[{min_val}, {max_val}]，"
                    f"使用默认值{definition.default_value}"
                )
                h2rope_ratio = definition.default_value
        
        # 标准转换公式
        lambda_weight = 1.0 - h2rope_ratio
        
        # 记录转换统计
        self._record_conversion('h2rope_ratio_to_lambda', h2rope_ratio, lambda_weight)
        
        return lambda_weight
    
    def convert_decay_rate_to_freq_ratio(self, decay_rate: float) -> float:
        """
        将衰减率转换为频率比例
        
        标准语义：
        - decay_rate: 相邻头频率衰减率，0.8表示每层频率×0.8
        - freq_ratio: 频率增长比例，1.25表示每层频率×1.25
        - 转换公式: freq_ratio = 1 / decay_rate
        
        Args:
            decay_rate: 频率衰减率
            
        Returns:
            频率增长比例
        """
        # 验证输入
        definition = ParameterRegistry.get_definition('frequency_decay_rate')
        if definition:
            min_val, max_val = definition.valid_range
            if not (min_val <= decay_rate <= max_val):
                warnings.warn(
                    f"decay_rate({decay_rate})超出范围[{min_val}, {max_val}]，"
                    f"使用默认值{definition.default_value}"
                )
                decay_rate = definition.default_value
        
        # 避免除零
        if abs(decay_rate) < 1e-6:
            warnings.warn("decay_rate接近0，使用默认freq_ratio=1.25")
            return 1.25
        
        # 标准转换公式
        freq_ratio = 1.0 / decay_rate
        
        # 限制合理范围
        freq_ratio = max(1.01, min(freq_ratio, 10.0))
        
        # 记录转换统计
        self._record_conversion('decay_rate_to_freq_ratio', decay_rate, freq_ratio)
        
        return freq_ratio
    
    def convert_base_freq_to_phi_min(self, base_frequency: float, 
                                    scaling_factor: float = 1e-4) -> float:
        """
        将基础频率转换为最小频率
        
        标准语义：
        - base_frequency: RoPE基础频率（如10000.0）
        - phi_min: H2-RoPE最小频率，应该是一个小值
        - 转换公式: phi_min = base_frequency * scaling_factor
        
        Args:
            base_frequency: 基础频率
            scaling_factor: 缩放因子
            
        Returns:
            最小频率
        """
        # 验证输入
        definition = ParameterRegistry.get_definition('base_frequency')
        if definition:
            min_val, max_val = definition.valid_range
            if not (min_val <= base_frequency <= max_val):
                warnings.warn(
                    f"base_frequency({base_frequency})超出范围[{min_val}, {max_val}]，"
                    f"使用默认值{definition.default_value}"
                )
                base_frequency = definition.default_value
        
        # 标准转换公式
        phi_min = base_frequency * scaling_factor
        
        # 确保在合理范围内
        phi_min = max(1e-6, min(phi_min, 1e-2))
        
        # 记录转换统计
        self._record_conversion('base_freq_to_phi_min', base_frequency, phi_min)
        
        return phi_min
    
    def convert_lambda_to_h2rope_ratio(self, lambda_weight: float) -> float:
        """
        将混合权重λ转换为H2-RoPE比例（逆转换）
        
        Args:
            lambda_weight: RoPE权重
            
        Returns:
            H2-RoPE比例
        """
        if not (0 <= lambda_weight <= 1):
            warnings.warn(f"lambda_weight({lambda_weight})应在[0,1]范围内")
            lambda_weight = max(0, min(lambda_weight, 1))
        
        h2rope_ratio = 1.0 - lambda_weight
        
        self._record_conversion('lambda_to_h2rope_ratio', lambda_weight, h2rope_ratio)
        
        return h2rope_ratio
    
    def convert_freq_ratio_to_decay_rate(self, freq_ratio: float) -> float:
        """
        将频率比例转换为衰减率（逆转换）
        
        Args:
            freq_ratio: 频率增长比例
            
        Returns:
            频率衰减率
        """
        if freq_ratio <= 1.0:
            warnings.warn(f"freq_ratio({freq_ratio})应该>1.0")
            freq_ratio = 1.25
        
        decay_rate = 1.0 / freq_ratio
        
        self._record_conversion('freq_ratio_to_decay_rate', freq_ratio, decay_rate)
        
        return decay_rate
    
    def _record_conversion(self, conversion_type: str, input_val: float, output_val: float):
        """记录转换统计"""
        if conversion_type not in self.conversion_stats:
            self.conversion_stats[conversion_type] = []
        
        self.conversion_stats[conversion_type].append({
            'input': input_val,
            'output': output_val,
            'timestamp': torch.tensor(0.0)  # 简化的时间戳
        })
    
    def get_conversion_stats(self) -> Dict[str, Any]:
        """获取转换统计"""
        stats = {}
        for conv_type, records in self.conversion_stats.items():
            if records:
                inputs = [r['input'] for r in records]
                outputs = [r['output'] for r in records]
                stats[conv_type] = {
                    'count': len(records),
                    'input_range': (min(inputs), max(inputs)),
                    'output_range': (min(outputs), max(outputs)),
                    'avg_input': sum(inputs) / len(inputs),
                    'avg_output': sum(outputs) / len(outputs)
                }
        return stats


class SemanticValidator:
    """语义验证器 - 确保跨模块语义一致性"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.converter = SemanticConverter()
    
    def validate_config_semantics(self, config_dict: Dict[str, Any], 
                                 module_name: str) -> Dict[str, Any]:
        """
        验证配置的语义一致性
        
        Args:
            config_dict: 配置字典
            module_name: 模块名称
            
        Returns:
            验证结果
        """
        validation_result = {
            'module': module_name,
            'consistent': True,
            'warnings': [],
            'errors': [],
            'standardized_params': {},
            'recommendations': []
        }
        
        # 检查每个已知参数
        for param_name, definition in ParameterRegistry.get_all_parameters().items():
            if param_name in config_dict:
                value = config_dict[param_name]
                
                # 基础验证
                param_warnings = ParameterRegistry.validate_parameter(param_name, value)
                validation_result['warnings'].extend(param_warnings)
                
                # 语义标准化
                try:
                    standardized = self._standardize_parameter(
                        param_name, value, definition.canonical_semantic
                    )
                    validation_result['standardized_params'][param_name] = standardized
                except Exception as e:
                    validation_result['errors'].append(
                        f"参数{param_name}标准化失败: {e}"
                    )
                    validation_result['consistent'] = False
        
        # 跨参数一致性检查
        consistency_issues = self._check_cross_parameter_consistency(
            validation_result['standardized_params']
        )
        validation_result['warnings'].extend(consistency_issues)
        
        # 生成建议
        validation_result['recommendations'] = self._generate_recommendations(
            validation_result, module_name
        )
        
        return validation_result
    
    def _standardize_parameter(self, param_name: str, value: float, 
                             semantic: ParameterSemantics) -> Dict[str, float]:
        """标准化单个参数"""
        standardized = {'original': value}
        
        if param_name == 'text_hybrid_ratio' or param_name == 'vision_hybrid_ratio':
            # 标准化为H2-RoPE比例和对应的lambda权重
            standardized['h2rope_ratio'] = value  # 已经是H2-RoPE比例
            standardized['lambda_weight'] = self.converter.convert_h2rope_ratio_to_lambda(value)
            standardized['rope_ratio'] = 1.0 - value
            
        elif param_name == 'frequency_decay_rate':
            # 标准化为衰减率和对应的增长比例
            standardized['decay_rate'] = value  # 已经是衰减率
            standardized['freq_ratio'] = self.converter.convert_decay_rate_to_freq_ratio(value)
            
        elif param_name == 'base_frequency':
            # 标准化为基础频率和对应的最小频率
            standardized['base_frequency'] = value  # 已经是基础频率
            standardized['phi_min'] = self.converter.convert_base_freq_to_phi_min(value)
            
        elif param_name == 'hyperbolic_alpha_max':
            # alpha_max直接使用，但检查合理性
            standardized['alpha_max'] = value
            if value > 10.0:
                standardized['recommended_alpha_max'] = 8.0
        
        return standardized
    
    def _check_cross_parameter_consistency(self, standardized_params: Dict[str, Dict[str, float]]) -> List[str]:
        """检查跨参数一致性"""
        issues = []
        
        # 检查混合比例一致性
        if 'text_hybrid_ratio' in standardized_params and 'vision_hybrid_ratio' in standardized_params:
            text_ratio = standardized_params['text_hybrid_ratio']['h2rope_ratio']
            vision_ratio = standardized_params['vision_hybrid_ratio']['h2rope_ratio']
            
            if abs(text_ratio - vision_ratio) > 0.1:  # 差异超过10%
                issues.append(
                    f"文本和视觉混合比例差异较大: text={text_ratio:.3f}, vision={vision_ratio:.3f}"
                )
        
        # 检查频率参数一致性
        if 'frequency_decay_rate' in standardized_params and 'base_frequency' in standardized_params:
            freq_ratio = standardized_params['frequency_decay_rate']['freq_ratio']
            if freq_ratio > 5.0:  # 频率变化过快
                issues.append(
                    f"频率变化过快(freq_ratio={freq_ratio:.2f})，可能导致高频信息丢失"
                )
        
        return issues
    
    def _generate_recommendations(self, validation_result: Dict[str, Any], 
                                module_name: str) -> List[str]:
        """生成优化建议"""
        recommendations = []
        
        if validation_result['errors']:
            recommendations.append(
                f"建议修复{module_name}中的{len(validation_result['errors'])}个配置错误"
            )
        
        if len(validation_result['warnings']) > 3:
            recommendations.append(
                f"建议检查{module_name}中的配置参数，发现{len(validation_result['warnings'])}个警告"
            )
        
        # 基于参数特征的建议
        standardized = validation_result['standardized_params']
        
        if 'text_hybrid_ratio' in standardized:
            ratio = standardized['text_hybrid_ratio']['h2rope_ratio']
            if ratio < 0.1:
                recommendations.append("H2-RoPE比例较低，考虑增加以获得更好的长程建模效果")
            elif ratio > 0.8:
                recommendations.append("H2-RoPE比例较高，考虑降低以平衡计算成本")
        
        if 'hyperbolic_alpha_max' in standardized:
            alpha_max = standardized['hyperbolic_alpha_max']['alpha_max']
            if alpha_max > 10.0:
                recommendations.append("alpha_max较大，建议降低到8.0以提高数值稳定性")
        
        return recommendations


class CrossModuleConsistencyChecker:
    """跨模块一致性检查器"""
    
    def __init__(self):
        self.validator = SemanticValidator()
        self.logger = logging.getLogger(__name__)
    
    def check_consistency_across_modules(self, 
                                       module_configs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """
        检查多个模块间的配置一致性
        
        Args:
            module_configs: 模块名 -> 配置字典的映射
            
        Returns:
            一致性检查结果
        """
        result = {
            'overall_consistent': True,
            'module_results': {},
            'cross_module_issues': [],
            'standardization_needed': [],
            'priority_fixes': []
        }
        
        # 验证每个模块
        module_standardized = {}
        for module_name, config in module_configs.items():
            module_result = self.validator.validate_config_semantics(config, module_name)
            result['module_results'][module_name] = module_result
            module_standardized[module_name] = module_result['standardized_params']
            
            if not module_result['consistent']:
                result['overall_consistent'] = False
        
        # 跨模块对比分析
        cross_issues = self._analyze_cross_module_differences(module_standardized)
        result['cross_module_issues'] = cross_issues
        
        if cross_issues:
            result['overall_consistent'] = False
        
        # 生成修复建议
        result['standardization_needed'] = self._identify_standardization_needs(module_standardized)
        result['priority_fixes'] = self._prioritize_fixes(result)
        
        return result
    
    def _analyze_cross_module_differences(self, 
                                        module_standardized: Dict[str, Dict[str, Dict[str, float]]]) -> List[str]:
        """分析跨模块差异"""
        issues = []
        
        # 找到所有模块都有的参数
        common_params = set()
        if module_standardized:
            common_params = set(next(iter(module_standardized.values())).keys())
            for module_params in module_standardized.values():
                common_params &= set(module_params.keys())
        
        # 检查公共参数的一致性
        for param_name in common_params:
            param_values = {}
            for module_name, module_params in module_standardized.items():
                if param_name in module_params:
                    # 使用标准化后的主要值进行比较
                    standardized_param = module_params[param_name]
                    if 'h2rope_ratio' in standardized_param:
                        param_values[module_name] = standardized_param['h2rope_ratio']
                    elif 'decay_rate' in standardized_param:
                        param_values[module_name] = standardized_param['decay_rate']
                    elif 'base_frequency' in standardized_param:
                        param_values[module_name] = standardized_param['base_frequency']
                    else:
                        param_values[module_name] = standardized_param.get('original', 0)
            
            # 检查是否存在显著差异
            if len(param_values) > 1:
                values = list(param_values.values())
                max_diff = max(values) - min(values)
                avg_value = sum(values) / len(values)
                
                if max_diff > avg_value * 0.1:  # 差异超过平均值的10%
                    issues.append(
                        f"参数{param_name}在不同模块间存在显著差异: {param_values}"
                    )
        
        return issues
    
    def _identify_standardization_needs(self, 
                                      module_standardized: Dict[str, Dict[str, Dict[str, float]]]) -> List[str]:
        """识别需要标准化的内容"""
        needs = []
        
        # 检查是否存在语义转换不一致
        conversion_patterns = {}
        
        for module_name, module_params in module_standardized.items():
            for param_name, param_data in module_params.items():
                if 'lambda_weight' in param_data and 'h2rope_ratio' in param_data:
                    # 检查lambda转换是否正确
                    expected_lambda = 1.0 - param_data['h2rope_ratio']
                    actual_lambda = param_data['lambda_weight']
                    
                    if abs(expected_lambda - actual_lambda) > 1e-6:
                        needs.append(
                            f"{module_name}中{param_name}的lambda转换不正确"
                        )
                
                if 'freq_ratio' in param_data and 'decay_rate' in param_data:
                    # 检查频率转换是否正确
                    expected_freq_ratio = 1.0 / param_data['decay_rate']
                    actual_freq_ratio = param_data['freq_ratio']
                    
                    if abs(expected_freq_ratio - actual_freq_ratio) > 0.01:
                        needs.append(
                            f"{module_name}中{param_name}的freq_ratio转换不正确"
                        )
        
        return needs
    
    def _prioritize_fixes(self, result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """优先级排序修复项"""
        fixes = []
        
        # 高优先级：影响训练正确性的问题
        for issue in result['cross_module_issues']:
            if 'hybrid_ratio' in issue or 'lambda' in issue:
                fixes.append({
                    'priority': 'high',
                    'type': 'semantic_inconsistency',
                    'description': issue,
                    'impact': '可能导致模型行为异常'
                })
        
        # 中优先级：参数转换问题
        for need in result['standardization_needed']:
            if '转换不正确' in need:
                fixes.append({
                    'priority': 'medium',
                    'type': 'conversion_error', 
                    'description': need,
                    'impact': '可能导致性能下降'
                })
        
        # 低优先级：配置警告
        for module_name, module_result in result['module_results'].items():
            if module_result['warnings']:
                fixes.append({
                    'priority': 'low',
                    'type': 'config_warning',
                    'description': f"{module_name}有{len(module_result['warnings'])}个配置警告",
                    'impact': '可能影响性能优化'
                })
        
        # 按优先级排序
        priority_order = {'high': 0, 'medium': 1, 'low': 2}
        fixes.sort(key=lambda x: priority_order[x['priority']])
        
        return fixes


# === 统一的语义转换接口 ===

_global_semantic_converter = None


def get_semantic_converter() -> SemanticConverter:
    """获取全局语义转换器"""
    global _global_semantic_converter
    if _global_semantic_converter is None:
        _global_semantic_converter = SemanticConverter()
    return _global_semantic_converter


def standardize_config_semantics(config: Dict[str, Any], 
                                module_name: str) -> Dict[str, Any]:
    """
    标准化配置语义
    
    Args:
        config: 原始配置字典
        module_name: 模块名称
        
    Returns:
        语义标准化后的配置
    """
    validator = SemanticValidator()
    result = validator.validate_config_semantics(config, module_name)
    
    # 构建标准化配置
    standardized_config = config.copy()
    
    for param_name, standardized_data in result['standardized_params'].items():
        # 保留原始值，添加标准化的派生值
        if 'lambda_weight' in standardized_data:
            standardized_config[f'{param_name}_lambda'] = standardized_data['lambda_weight']
        if 'freq_ratio' in standardized_data:
            standardized_config[f'{param_name}_freq_ratio'] = standardized_data['freq_ratio']
        if 'phi_min' in standardized_data:
            standardized_config[f'{param_name}_phi_min'] = standardized_data['phi_min']
    
    # 添加验证信息到配置元数据
    if '_semantic_validation' not in standardized_config:
        standardized_config['_semantic_validation'] = {}
    
    standardized_config['_semantic_validation'][module_name] = {
        'consistent': result['consistent'],
        'warnings': result['warnings'],
        'recommendations': result['recommendations']
    }
    
    return standardized_config


def check_multi_module_consistency(module_configs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    检查多模块配置一致性
    
    Args:
        module_configs: 模块配置字典
        
    Returns:
        一致性检查结果
    """
    checker = CrossModuleConsistencyChecker()
    return checker.check_consistency_across_modules(module_configs)


# === 便捷函数 ===

def safe_convert_hybrid_ratio(hybrid_ratio: float, 
                             source_semantic: str = "h2rope_ratio") -> Dict[str, float]:
    """
    安全转换混合比例
    
    Args:
        hybrid_ratio: 混合比例值
        source_semantic: 源语义 ("h2rope_ratio" 或 "rope_ratio")
        
    Returns:
        包含各种语义的转换结果
    """
    converter = get_semantic_converter()
    
    if source_semantic == "h2rope_ratio":
        return {
            'h2rope_ratio': hybrid_ratio,
            'rope_ratio': 1.0 - hybrid_ratio,
            'lambda_weight': converter.convert_h2rope_ratio_to_lambda(hybrid_ratio)
        }
    elif source_semantic == "rope_ratio":
        h2rope_ratio = 1.0 - hybrid_ratio
        return {
            'h2rope_ratio': h2rope_ratio,
            'rope_ratio': hybrid_ratio,
            'lambda_weight': converter.convert_h2rope_ratio_to_lambda(h2rope_ratio)
        }
    else:
        raise ValueError(f"不支持的源语义: {source_semantic}")


def safe_convert_frequency_params(frequency_decay_rate: float) -> Dict[str, float]:
    """
    安全转换频率参数
    
    Args:
        frequency_decay_rate: 频率衰减率
        
    Returns:
        包含各种语义的转换结果
    """
    converter = get_semantic_converter()
    
    return {
        'decay_rate': frequency_decay_rate,
        'freq_ratio': converter.convert_decay_rate_to_freq_ratio(frequency_decay_rate),
        'growth_factor': 1.0 / frequency_decay_rate
    }