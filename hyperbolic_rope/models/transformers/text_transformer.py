"""
H2-RoPE文本Transformer

基于H2-RoPE的文本Transformer实现，专为语言建模和长上下文任务设计：
- 集成H2多头注意力
- 支持超长上下文（32k+）
- 高效的KV缓存机制
- 消融研究友好
"""

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from typing import Optional, Tuple, Union, Dict, Any, List
import math
import warnings
from dataclasses import dataclass, field

from .attention_layers import H2MultiHeadAttention, H2AttentionConfig, PositionEncodingType


@dataclass
class H2TransformerConfig:
    """H2-RoPE Transformer配置"""
    
    # 模型基础参数
    vocab_size: int = 30522
    d_model: int = 768
    num_layers: int = 12
    num_heads: int = 12
    intermediate_size: int = 3072
    
    # 序列参数
    max_seq_len: int = 2048
    max_context_len: int = 32768  # 支持的最大上下文长度
    
    # 位置编码配置
    position_encoding_type: PositionEncodingType = PositionEncodingType.H2ROPE_1D
    rope_config: Optional[Dict] = None
    
    # Transformer参数
    hidden_dropout: float = 0.1
    attention_dropout: float = 0.1
    layer_norm_eps: float = 1e-5
    use_bias: bool = True
    
    # 激活函数
    activation_function: str = "gelu"  # gelu, relu, swish, geglu
    
    # 正则化
    use_layer_norm: bool = True
    norm_type: str = "layer_norm"  # layer_norm, rms_norm
    
    # Flash-Attention和优化
    use_flash_attention: bool = True
    use_gradient_checkpointing: bool = False
    use_kv_cache: bool = False
    
    # 长上下文优化
    use_sliding_window: bool = False
    sliding_window_size: int = 4096
    
    # 消融研究
    ablation_mode: str = "none"  # none, no_rope, classical_rope_only
    
    # 初始化参数
    initializer_range: float = 0.02
    
    # 任务相关
    tie_word_embeddings: bool = False
    pad_token_id: Optional[int] = None
    
    # 调试选项
    debug_mode: bool = False
    profile_performance: bool = False


class H2TransformerEmbedding(nn.Module):
    """H2-Transformer嵌入层"""
    
    def __init__(self, config: H2TransformerConfig):
        super().__init__()
        self.config = config
        
        # 词嵌入（不包含位置编码，由注意力层处理）
        self.word_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        
        # Dropout
        self.dropout = nn.Dropout(config.hidden_dropout)
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        nn.init.normal_(self.word_embeddings.weight, std=self.config.initializer_range)
    
    def forward(self, input_ids: Tensor) -> Tensor:
        """前向传播"""
        embeddings = self.word_embeddings(input_ids)
        embeddings = self.dropout(embeddings)
        return embeddings


class H2TransformerMLP(nn.Module):
    """H2-Transformer MLP层"""
    
    def __init__(self, config: H2TransformerConfig):
        super().__init__()
        self.config = config
        
        # MLP层
        self.up_proj = nn.Linear(config.d_model, config.intermediate_size, bias=config.use_bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.d_model, bias=config.use_bias)
        
        # 激活函数
        if config.activation_function == "gelu":
            self.activation = nn.GELU()
        elif config.activation_function == "relu":
            self.activation = nn.ReLU()
        elif config.activation_function == "swish":
            self.activation = nn.SiLU()  # SiLU is Swish
        else:
            raise ValueError(f"不支持的激活函数: {config.activation_function}")
        
        # Dropout
        self.dropout = nn.Dropout(config.hidden_dropout)
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        nn.init.normal_(self.up_proj.weight, std=self.config.initializer_range)
        nn.init.normal_(self.down_proj.weight, std=self.config.initializer_range)
        if self.config.use_bias:
            nn.init.zeros_(self.up_proj.bias)
            nn.init.zeros_(self.down_proj.bias)
    
    def forward(self, x: Tensor) -> Tensor:
        """前向传播"""
        hidden = self.up_proj(x)
        hidden = self.activation(hidden)
        hidden = self.dropout(hidden)
        output = self.down_proj(hidden)
        return output


class H2TransformerLayer(nn.Module):
    """H2-Transformer层"""
    
    def __init__(self, config: H2TransformerConfig, layer_idx: int = 0):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        
        # 注意力层配置
        attention_config = H2AttentionConfig(
            d_model=config.d_model,
            num_heads=config.num_heads,
            position_encoding_type=config.position_encoding_type,
            rope_config=config.rope_config,
            attention_dropout=config.attention_dropout,
            use_bias=config.use_bias,
            use_flash_attention=config.use_flash_attention,
            use_kv_cache=config.use_kv_cache,
            max_seq_len_cache=config.max_context_len,
            ablation_mode=config.ablation_mode,
            debug_mode=config.debug_mode,
            profile_performance=config.profile_performance
        )
        
        # 多头注意力
        self.self_attention = H2MultiHeadAttention(attention_config)
        
        # MLP
        self.mlp = H2TransformerMLP(config)
        
        # Layer Norm
        if config.norm_type == "layer_norm":
            self.input_layernorm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
            self.post_attention_layernorm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        elif config.norm_type == "rms_norm":
            # RMSNorm实现
            self.input_layernorm = RMSNorm(config.d_model, eps=config.layer_norm_eps)
            self.post_attention_layernorm = RMSNorm(config.d_model, eps=config.layer_norm_eps)
        else:
            raise ValueError(f"不支持的norm类型: {config.norm_type}")
    
    def forward(self,
                hidden_states: Tensor,
                attention_mask: Optional[Tensor] = None,
                position_info: Optional[Dict] = None,
                use_kv_cache: bool = False,
                cache_position: Optional[int] = None,
                is_causal: bool = False) -> Tuple[Tensor, Optional[Dict]]:
        """前向传播"""
        
        # 注意力层（Pre-LN）
        normed_hidden = self.input_layernorm(hidden_states)
        attn_output, cache_info = self.self_attention(
            query=normed_hidden,
            attention_mask=attention_mask,
            position_info=position_info,
            is_causal=is_causal,
            use_kv_cache=use_kv_cache,
            cache_position=cache_position
        )
        
        # 残差连接
        hidden_states = hidden_states + attn_output
        
        # MLP层（Pre-LN）
        normed_hidden = self.post_attention_layernorm(hidden_states)
        mlp_output = self.mlp(normed_hidden)
        
        # 残差连接
        hidden_states = hidden_states + mlp_output
        
        return hidden_states, cache_info


class RMSNorm(nn.Module):
    """RMS Layer Normalization"""
    
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
    
    def forward(self, hidden_states: Tensor) -> Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class H2TransformerForLM(nn.Module):
    """
    H2-RoPE语言建模Transformer
    
    完整的语言建模Transformer，集成H2-RoPE位置编码：
    - 支持超长上下文（32k+）
    - 高效的KV缓存
    - 消融研究友好
    - Flash-Attention优化
    """
    
    def __init__(self, config: H2TransformerConfig):
        super().__init__()
        self.config = config
        
        # 嵌入层
        self.embeddings = H2TransformerEmbedding(config)
        
        # Transformer层
        self.layers = nn.ModuleList([
            H2TransformerLayer(config, layer_idx=i)
            for i in range(config.num_layers)
        ])
        
        # 最终Layer Norm
        if config.norm_type == "layer_norm":
            self.final_layer_norm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        elif config.norm_type == "rms_norm":
            self.final_layer_norm = RMSNorm(config.d_model, eps=config.layer_norm_eps)
        
        # 语言建模头
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        
        # 权重共享
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embeddings.word_embeddings.weight
        
        # 梯度检查点
        self.gradient_checkpointing = config.use_gradient_checkpointing
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        # LM head初始化
        nn.init.normal_(self.lm_head.weight, std=self.config.initializer_range)
    
    def forward(self,
                input_ids: Tensor,
                attention_mask: Optional[Tensor] = None,
                position_info: Optional[Dict] = None,
                labels: Optional[Tensor] = None,
                use_kv_cache: bool = False,
                cache_position: Optional[int] = None,
                is_causal: bool = True,
                return_dict: bool = True) -> Union[Tensor, Dict[str, Any]]:
        """
        前向传播
        
        Args:
            input_ids: 输入token ID，shape: (batch_size, seq_len)
            attention_mask: 注意力掩码
            position_info: 位置信息字典
            labels: 标签（用于计算损失）
            use_kv_cache: 是否使用KV缓存
            cache_position: 缓存位置
            is_causal: 是否使用因果掩码
            return_dict: 是否返回字典格式
        
        Returns:
            模型输出
        """
        batch_size, seq_len = input_ids.shape
        
        # 嵌入
        hidden_states = self.embeddings(input_ids)
        
        # 准备注意力掩码
        if attention_mask is not None and attention_mask.dim() == 2:
            # 扩展掩码维度以适应多头注意力
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)
            attention_mask = (1.0 - attention_mask) * torch.finfo(hidden_states.dtype).min
        
        # Transformer层
        all_cache_info = []
        
        for i, layer in enumerate(self.layers):
            if self.gradient_checkpointing and self.training:
                # 梯度检查点
                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(*inputs)
                    return custom_forward
                
                hidden_states, cache_info = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(layer),
                    hidden_states,
                    attention_mask,
                    position_info,
                    use_kv_cache,
                    cache_position,
                    is_causal
                )
            else:
                hidden_states, cache_info = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_info=position_info,
                    use_kv_cache=use_kv_cache,
                    cache_position=cache_position,
                    is_causal=is_causal
                )
            
            all_cache_info.append(cache_info)
        
        # 最终Layer Norm
        hidden_states = self.final_layer_norm(hidden_states)
        
        # 语言建模头
        logits = self.lm_head(hidden_states)
        
        # 计算损失（如果提供了标签）
        loss = None
        if labels is not None:
            # 移位标签用于因果语言建模
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            # 计算交叉熵损失
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
        
        # 返回结果
        if return_dict:
            return {
                'logits': logits,
                'loss': loss,
                'hidden_states': hidden_states,
                'cache_info': all_cache_info
            }
        else:
            outputs = (logits,)
            if loss is not None:
                outputs = (loss,) + outputs
            return outputs
    
    def generate(self,
                input_ids: Tensor,
                max_length: int = 100,
                temperature: float = 1.0,
                top_k: int = 50,
                top_p: float = 0.95,
                do_sample: bool = True,
                use_kv_cache: bool = True) -> Tensor:
        """
        文本生成
        
        简化的生成接口，支持KV缓存的高效推理
        """
        self.eval()
        
        with torch.no_grad():
            batch_size, seq_len = input_ids.shape
            generated_ids = input_ids.clone()
            
            # 初始前向传播
            outputs = self.forward(
                input_ids,
                use_kv_cache=use_kv_cache,
                cache_position=0,
                return_dict=True
            )
            
            for step in range(max_length - seq_len):
                # 获取最后一个token的logits
                next_token_logits = outputs['logits'][:, -1, :]
                
                # 温度缩放
                if temperature != 1.0:
                    next_token_logits = next_token_logits / temperature
                
                # Top-k和Top-p过滤
                if top_k > 0:
                    top_k_logits, _ = torch.topk(next_token_logits, top_k)
                    next_token_logits[next_token_logits < top_k_logits[..., [-1]]] = float('-inf')
                
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    next_token_logits[indices_to_remove] = float('-inf')
                
                # 采样下一个token
                if do_sample:
                    probs = F.softmax(next_token_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                
                # 更新generated_ids
                generated_ids = torch.cat([generated_ids, next_token], dim=1)
                
                # 增量前向传播（利用KV缓存）
                if use_kv_cache:
                    outputs = self.forward(
                        next_token,
                        use_kv_cache=True,
                        cache_position=seq_len + step,
                        return_dict=True
                    )
                else:
                    # 重新计算整个序列
                    outputs = self.forward(
                        generated_ids,
                        return_dict=True
                    )
        
        return generated_ids
    
    def get_num_params(self, non_embedding: bool = False) -> int:
        """获取参数数量"""
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.embeddings.word_embeddings.weight.numel()
        return n_params
    
    def extra_repr(self) -> str:
        """模块字符串表示"""
        return (f'vocab_size={self.config.vocab_size}, '
                f'd_model={self.config.d_model}, '
                f'num_layers={self.config.num_layers}, '
                f'num_heads={self.config.num_heads}, '
                f'max_seq_len={self.config.max_seq_len}, '
                f'position_encoding={self.config.position_encoding_type.value}')