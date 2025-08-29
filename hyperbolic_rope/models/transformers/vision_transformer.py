"""
H2-RoPE视觉Transformer (H2-ViT)

基于H2-RoPE 2D位置编码的视觉Transformer实现：
- 支持2D H2-RoPE位置编码
- 分辨率外推能力
- 高效的patch处理
- 多种视觉任务支持
"""

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from typing import Optional, Tuple, Union, Dict, Any, List
import math
import warnings
from dataclasses import dataclass
from PIL import Image
import numpy as np

from .attention_layers import H2MultiHeadAttention, H2AttentionConfig, PositionEncodingType


@dataclass
class H2ViTConfig:
    """H2-ViT配置"""
    
    # 图像参数
    image_size: Union[int, Tuple[int, int]] = 224
    patch_size: Union[int, Tuple[int, int]] = 16
    in_channels: int = 3
    
    # 模型参数
    d_model: int = 768
    num_layers: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0  # MLP hidden_size / d_model
    
    # 位置编码配置
    position_encoding_type: PositionEncodingType = PositionEncodingType.H2ROPE_2D
    rope_config: Optional[Dict] = None
    
    # 正则化参数
    dropout: float = 0.1
    attention_dropout: float = 0.1
    drop_path: float = 0.0  # Stochastic depth
    layer_norm_eps: float = 1e-6
    
    # 分类头
    num_classes: int = 1000
    classifier_dropout: float = 0.0
    
    # 高级选项
    use_cls_token: bool = True  # 是否使用[CLS] token
    use_mean_pooling: bool = False  # 是否使用平均池化替代CLS token
    
    # Flash-Attention和优化
    use_flash_attention: bool = True
    use_gradient_checkpointing: bool = False
    
    # 分辨率外推
    enable_resolution_extrapolation: bool = True
    max_extrapolation_factor: float = 4.0
    
    # 消融研究
    ablation_mode: str = "none"  # none, no_rope, classical_rope_only
    
    # 初始化参数
    initializer_range: float = 0.02
    
    # 调试选项
    debug_mode: bool = False
    profile_performance: bool = False


class H2PatchEmbedding(nn.Module):
    """H2-ViT补丁嵌入层"""
    
    def __init__(self, config: H2ViTConfig):
        super().__init__()
        self.config = config
        
        # 处理图像和补丁尺寸
        if isinstance(config.image_size, int):
            self.image_size = (config.image_size, config.image_size)
        else:
            self.image_size = config.image_size
        
        if isinstance(config.patch_size, int):
            self.patch_size = (config.patch_size, config.patch_size)
        else:
            self.patch_size = config.patch_size
        
        # 计算补丁数量
        self.num_patches_h = self.image_size[0] // self.patch_size[0]
        self.num_patches_w = self.image_size[1] // self.patch_size[1]
        self.num_patches = self.num_patches_h * self.num_patches_w
        
        # 补丁投影（使用卷积实现）
        self.patch_projection = nn.Conv2d(
            config.in_channels,
            config.d_model,
            kernel_size=self.patch_size,
            stride=self.patch_size
        )
        
        # Dropout
        self.dropout = nn.Dropout(config.dropout)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        nn.init.normal_(self.patch_projection.weight, std=self.config.initializer_range)
        nn.init.zeros_(self.patch_projection.bias)
    
    def forward(self, x: Tensor) -> Tuple[Tensor, Tuple[int, int]]:
        """
        前向传播
        
        Args:
            x: 图像张量，shape: (batch_size, channels, height, width)
        
        Returns:
            (patch_embeddings, (height_patches, width_patches))
        """
        batch_size, channels, height, width = x.shape
        
        # 计算实际的patch数量（支持不同分辨率）
        height_patches = height // self.patch_size[0]
        width_patches = width // self.patch_size[1]
        
        # 补丁投影
        x = self.patch_projection(x)  # (batch, d_model, height_patches, width_patches)
        
        # 重塑为序列格式
        x = x.flatten(2).transpose(1, 2)  # (batch, num_patches, d_model)
        
        # Dropout
        x = self.dropout(x)
        
        return x, (height_patches, width_patches)


class H2ViTLayer(nn.Module):
    """H2-ViT Transformer层"""
    
    def __init__(self, config: H2ViTConfig, layer_idx: int = 0):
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
            use_flash_attention=config.use_flash_attention,
            ablation_mode=config.ablation_mode,
            debug_mode=config.debug_mode,
            profile_performance=config.profile_performance
        )
        
        # 多头注意力
        self.attention = H2MultiHeadAttention(attention_config)
        
        # Layer Norm
        self.norm1 = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.norm2 = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        
        # MLP
        mlp_hidden_size = int(config.d_model * config.mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(config.d_model, mlp_hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(mlp_hidden_size, config.d_model),
            nn.Dropout(config.dropout)
        )
        
        # Stochastic Depth (Drop Path)
        if config.drop_path > 0.0:
            self.drop_path = DropPath(config.drop_path)
        else:
            self.drop_path = nn.Identity()
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=self.config.initializer_range)
                nn.init.zeros_(module.bias)
    
    def forward(self,
                x: Tensor,
                height: Optional[int] = None,
                width: Optional[int] = None,
                attention_mask: Optional[Tensor] = None) -> Tensor:
        """前向传播"""
        
        # 准备位置信息（用于2D位置编码）
        position_info = {}
        if height is not None and width is not None:
            position_info = {'height': height, 'width': width}
        
        # 自注意力（Pre-LN）
        normed_x = self.norm1(x)
        attn_output, _ = self.attention(
            query=normed_x,
            attention_mask=attention_mask,
            position_info=position_info
        )
        
        # 残差连接 + Drop Path
        x = x + self.drop_path(attn_output)
        
        # MLP（Pre-LN）
        normed_x = self.norm2(x)
        mlp_output = self.mlp(normed_x)
        
        # 残差连接 + Drop Path
        x = x + self.drop_path(mlp_output)
        
        return x


class DropPath(nn.Module):
    """
    Stochastic Depth (Drop Path)
    
    随机丢弃路径实现，用于正则化
    """
    
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob
    
    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()  # binarize
        output = x.div(keep_prob) * random_tensor
        return output


class H2ViTForClassification(nn.Module):
    """
    H2-RoPE视觉Transformer分类模型
    
    基于H2-RoPE 2D位置编码的完整ViT实现：
    - 支持2D位置编码和分辨率外推
    - 高效的patch处理和多头注意力
    - 灵活的分类头设计
    - 消融研究友好
    """
    
    def __init__(self, config: H2ViTConfig):
        super().__init__()
        self.config = config
        
        # 补丁嵌入
        self.patch_embedding = H2PatchEmbedding(config)
        
        # CLS token（可选）
        if config.use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, config.d_model))
        else:
            self.cls_token = None
        
        # Transformer层
        self.layers = nn.ModuleList([
            H2ViTLayer(config, layer_idx=i)
            for i in range(config.num_layers)
        ])
        
        # 最终Layer Norm
        self.norm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        
        # 分类头
        if config.num_classes > 0:
            self.classifier = nn.Sequential(
                nn.Dropout(config.classifier_dropout),
                nn.Linear(config.d_model, config.num_classes)
            )
        else:
            self.classifier = nn.Identity()
        
        # 梯度检查点
        self.gradient_checkpointing = config.use_gradient_checkpointing
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        # CLS token初始化
        if self.cls_token is not None:
            nn.init.normal_(self.cls_token, std=self.config.initializer_range)
        
        # 分类器初始化
        if hasattr(self.classifier, '1') and isinstance(self.classifier[1], nn.Linear):
            nn.init.normal_(self.classifier[1].weight, std=self.config.initializer_range)
            nn.init.zeros_(self.classifier[1].bias)
    
    def forward(self,
                x: Tensor,
                attention_mask: Optional[Tensor] = None,
                labels: Optional[Tensor] = None,
                return_dict: bool = True) -> Union[Tensor, Dict[str, Any]]:
        """
        前向传播
        
        Args:
            x: 图像张量，shape: (batch_size, channels, height, width)
            attention_mask: 注意力掩码
            labels: 标签（用于计算损失）
            return_dict: 是否返回字典格式
        
        Returns:
            模型输出
        """
        batch_size, channels, height, width = x.shape
        
        # 补丁嵌入
        patch_embeddings, (height_patches, width_patches) = self.patch_embedding(x)
        
        # 添加CLS token（如果使用）
        if self.cls_token is not None:
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)
            embeddings = torch.cat([cls_tokens, patch_embeddings], dim=1)
            # 更新序列长度（用于注意力掩码）
            seq_len = embeddings.shape[1]
        else:
            embeddings = patch_embeddings
            seq_len = embeddings.shape[1]
        
        # 处理注意力掩码
        if attention_mask is not None:
            if attention_mask.shape[1] != seq_len:
                # 如果掩码长度不匹配，假设是针对patch的，需要添加CLS token位置
                if self.cls_token is not None:
                    cls_mask = torch.ones(batch_size, 1, device=attention_mask.device, dtype=attention_mask.dtype)
                    attention_mask = torch.cat([cls_mask, attention_mask], dim=1)
        
        # Transformer层
        hidden_states = embeddings
        
        for i, layer in enumerate(self.layers):
            if self.gradient_checkpointing and self.training:
                # 梯度检查点
                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(*inputs)
                    return custom_forward
                
                hidden_states = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(layer),
                    hidden_states,
                    height_patches,
                    width_patches,
                    attention_mask
                )
            else:
                hidden_states = layer(
                    hidden_states,
                    height=height_patches,
                    width=width_patches,
                    attention_mask=attention_mask
                )
        
        # 最终Layer Norm
        hidden_states = self.norm(hidden_states)
        
        # 池化和分类
        if self.config.use_cls_token:
            # 使用CLS token进行分类
            pooled_output = hidden_states[:, 0]  # 取CLS token
        elif self.config.use_mean_pooling:
            # 使用平均池化
            pooled_output = hidden_states[:, 1:].mean(dim=1) if self.cls_token is not None else hidden_states.mean(dim=1)
        else:
            # 使用第一个token（当没有CLS token时）
            pooled_output = hidden_states[:, 0]
        
        # 分类预测
        logits = self.classifier(pooled_output)
        
        # 计算损失（如果提供了标签）
        loss = None
        if labels is not None:
            if self.config.num_classes == 1:
                # 回归任务
                loss_fct = nn.MSELoss()
                loss = loss_fct(logits.squeeze(), labels.squeeze())
            else:
                # 分类任务
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(logits, labels)
        
        # 返回结果
        if return_dict:
            return {
                'logits': logits,
                'loss': loss,
                'hidden_states': hidden_states,
                'pooled_output': pooled_output
            }
        else:
            outputs = (logits,)
            if loss is not None:
                outputs = (loss,) + outputs
            return outputs
    
    def forward_with_resolution_extrapolation(self,
                                            x: Tensor,
                                            target_size: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
        """
        支持分辨率外推的前向传播
        
        Args:
            x: 图像张量
            target_size: 目标尺寸（如果与训练尺寸不同）
        
        Returns:
            模型输出
        """
        if not self.config.enable_resolution_extrapolation:
            raise RuntimeError("分辨率外推功能未启用")
        
        original_size = (x.shape[2], x.shape[3])
        
        if target_size is not None and target_size != original_size:
            # 检查外推倍数
            scale_h = target_size[0] / self.config.image_size[0] if isinstance(self.config.image_size, (list, tuple)) else target_size[0] / self.config.image_size
            scale_w = target_size[1] / self.config.image_size[1] if isinstance(self.config.image_size, (list, tuple)) else target_size[1] / self.config.image_size
            max_scale = max(scale_h, scale_w)
            
            if max_scale > self.config.max_extrapolation_factor:
                warnings.warn(f"外推倍数({max_scale:.2f})超过推荐限制({self.config.max_extrapolation_factor})")
        
        return self.forward(x, return_dict=True)
    
    def get_attention_maps(self,
                          x: Tensor,
                          layer_idx: int = -1,
                          head_idx: Optional[int] = None) -> Tensor:
        """
        获取注意力图（用于可视化分析）
        
        Args:
            x: 输入图像
            layer_idx: 层索引（-1表示最后一层）
            head_idx: 注意力头索引（None表示所有头的平均）
        
        Returns:
            注意力权重张量
        """
        self.eval()
        
        with torch.no_grad():
            # 补丁嵌入
            patch_embeddings, (height_patches, width_patches) = self.patch_embedding(x)
            
            # 添加CLS token
            if self.cls_token is not None:
                cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
                embeddings = torch.cat([cls_tokens, patch_embeddings], dim=1)
            else:
                embeddings = patch_embeddings
            
            # 前向到指定层
            hidden_states = embeddings
            target_layer_idx = layer_idx if layer_idx >= 0 else len(self.layers) + layer_idx
            
            for i in range(target_layer_idx + 1):
                if i < target_layer_idx:
                    hidden_states = self.layers[i](
                        hidden_states,
                        height=height_patches,
                        width=width_patches
                    )
                else:
                    # 在目标层获取注意力权重
                    position_info = {'height': height_patches, 'width': width_patches}
                    normed_hidden = self.layers[i].norm1(hidden_states)
                    attention_weights = self.layers[i].attention.get_attention_weights(
                        normed_hidden,
                        position_info=position_info
                    )
        
        # 处理注意力头选择
        if head_idx is not None:
            attention_weights = attention_weights[:, head_idx:head_idx+1]
        else:
            # 平均所有头
            attention_weights = attention_weights.mean(dim=1, keepdim=True)
        
        return attention_weights
    
    def get_num_params(self, non_embedding: bool = False) -> int:
        """获取参数数量"""
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.patch_embedding.patch_projection.weight.numel()
            n_params -= self.patch_embedding.patch_projection.bias.numel()
            if self.cls_token is not None:
                n_params -= self.cls_token.numel()
        return n_params
    
    def extra_repr(self) -> str:
        """模块字符串表示"""
        return (f'image_size={self.config.image_size}, '
                f'patch_size={self.config.patch_size}, '
                f'd_model={self.config.d_model}, '
                f'num_layers={self.config.num_layers}, '
                f'num_heads={self.config.num_heads}, '
                f'num_classes={self.config.num_classes}, '
                f'position_encoding={self.config.position_encoding_type.value}')