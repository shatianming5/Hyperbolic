"""
H2-RoPE多模态Transformer

集成1D和2D H2-RoPE的多模态Transformer实现：
- 文本编码器：1D H2-RoPE
- 视觉编码器：2D H2-RoPE  
- 跨模态融合：统一的多模态注意力
- 支持图文检索、VQA、图像描述等任务
"""

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from typing import Optional, Tuple, Union, Dict, Any, List
import math
import warnings
from dataclasses import dataclass
from enum import Enum

from .text_transformer import H2TransformerForLM, H2TransformerConfig
from .vision_transformer import H2ViTForClassification, H2ViTConfig
from .attention_layers import H2MultiHeadAttention, H2AttentionConfig, PositionEncodingType


class MultimodalFusionType(Enum):
    """多模态融合类型"""
    EARLY_FUSION = "early_fusion"         # 早期融合：在嵌入层融合
    LATE_FUSION = "late_fusion"           # 后期融合：在输出层融合
    CROSS_ATTENTION = "cross_attention"   # 交叉注意力融合
    DUAL_ENCODER = "dual_encoder"         # 双编码器结构
    UNIFIED_ENCODER = "unified_encoder"   # 统一编码器结构


class PoolingStrategy(Enum):
    """池化策略"""
    CLS_TOKEN = "cls_token"      # 使用CLS token
    MEAN_POOLING = "mean"        # 平均池化
    MAX_POOLING = "max"          # 最大池化
    ATTENTION_POOLING = "attention"  # 注意力池化


@dataclass
class H2MultimodalConfig:
    """H2多模态Transformer配置"""
    
    # 基础参数
    d_model: int = 768
    max_text_len: int = 77
    max_image_patches: int = 196  # 14x14 for 224x224 images with 16x16 patches
    
    # 文本编码器配置
    text_config: Optional[H2TransformerConfig] = None
    
    # 视觉编码器配置
    vision_config: Optional[H2ViTConfig] = None
    
    # 多模态融合配置
    fusion_type: MultimodalFusionType = MultimodalFusionType.CROSS_ATTENTION
    num_fusion_layers: int = 4
    cross_attention_dropout: float = 0.1
    
    # 投影层配置
    text_projection_dim: Optional[int] = None    # 默认与d_model相同
    vision_projection_dim: Optional[int] = None  # 默认与d_model相同
    projection_dropout: float = 0.1
    
    # 池化策略
    text_pooling: PoolingStrategy = PoolingStrategy.CLS_TOKEN
    vision_pooling: PoolingStrategy = PoolingStrategy.CLS_TOKEN
    
    # 任务头配置
    num_classes: Optional[int] = None            # 分类任务类别数
    enable_text_generation: bool = False         # 是否支持文本生成
    enable_image_text_matching: bool = True     # 是否支持图文匹配
    
    # 对比学习配置
    temperature: float = 0.07                    # InfoNCE温度参数
    use_learnable_temperature: bool = False      # 是否学习温度参数
    
    # 正则化
    dropout: float = 0.1
    layer_norm_eps: float = 1e-5
    
    # 优化选项
    use_gradient_checkpointing: bool = False
    use_flash_attention: bool = True
    
    # 初始化
    initializer_range: float = 0.02
    
    # 消融研究
    ablation_mode: str = "none"  # none, text_only, vision_only, no_cross_attention
    
    # 调试选项
    debug_mode: bool = False
    profile_performance: bool = False


class CrossModalAttention(nn.Module):
    """跨模态注意力层"""
    
    def __init__(self, config: H2MultimodalConfig):
        super().__init__()
        self.config = config
        
        # 注意力配置
        attention_config = H2AttentionConfig(
            d_model=config.d_model,
            num_heads=12,  # 可以从config中配置
            attention_dropout=config.cross_attention_dropout,
            use_flash_attention=config.use_flash_attention,
            debug_mode=config.debug_mode
        )
        
        # 文本到视觉的注意力
        self.text_to_vision_attention = H2MultiHeadAttention(attention_config)
        
        # 视觉到文本的注意力
        self.vision_to_text_attention = H2MultiHeadAttention(attention_config)
        
        # Layer Norm
        self.text_norm1 = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.text_norm2 = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.vision_norm1 = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.vision_norm2 = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        
        # MLP
        mlp_dim = config.d_model * 4
        self.text_mlp = nn.Sequential(
            nn.Linear(config.d_model, mlp_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(mlp_dim, config.d_model),
            nn.Dropout(config.dropout)
        )
        
        self.vision_mlp = nn.Sequential(
            nn.Linear(config.d_model, mlp_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(mlp_dim, config.d_model),
            nn.Dropout(config.dropout)
        )
    
    def forward(self,
                text_features: Tensor,
                vision_features: Tensor,
                text_attention_mask: Optional[Tensor] = None,
                vision_attention_mask: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """前向传播"""
        
        # 文本到视觉的交叉注意力
        text_normed = self.text_norm1(text_features)
        text_cross_attn, _ = self.text_to_vision_attention(
            query=text_normed,
            key=vision_features,
            value=vision_features,
            attention_mask=vision_attention_mask
        )
        text_features = text_features + text_cross_attn
        
        # 文本MLP
        text_normed = self.text_norm2(text_features)
        text_mlp_out = self.text_mlp(text_normed)
        text_features = text_features + text_mlp_out
        
        # 视觉到文本的交叉注意力
        vision_normed = self.vision_norm1(vision_features)
        vision_cross_attn, _ = self.vision_to_text_attention(
            query=vision_normed,
            key=text_features,
            value=text_features,
            attention_mask=text_attention_mask
        )
        vision_features = vision_features + vision_cross_attn
        
        # 视觉MLP
        vision_normed = self.vision_norm2(vision_features)
        vision_mlp_out = self.vision_mlp(vision_normed)
        vision_features = vision_features + vision_mlp_out
        
        return text_features, vision_features


class AttentionPooling(nn.Module):
    """注意力池化层"""
    
    def __init__(self, d_model: int, num_heads: int = 8):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        self.query = nn.Parameter(torch.randn(1, 1, d_model))
        self.attention = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x: Tensor, attention_mask: Optional[Tensor] = None) -> Tensor:
        """
        Args:
            x: 输入序列，shape: (batch_size, seq_len, d_model)
            attention_mask: 注意力掩码，shape: (batch_size, seq_len)
        
        Returns:
            池化后的表示，shape: (batch_size, d_model)
        """
        batch_size = x.shape[0]
        
        # 扩展查询向量
        query = self.query.expand(batch_size, -1, -1)  # (batch_size, 1, d_model)
        
        # 应用注意力
        if attention_mask is not None:
            # 转换掩码格式
            key_padding_mask = attention_mask == 0  # True表示需要掩码的位置
        else:
            key_padding_mask = None
        
        output, _ = self.attention(
            query=query,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask
        )
        
        # Layer Norm
        output = self.norm(output)
        
        return output.squeeze(1)  # (batch_size, d_model)


class H2MultimodalTransformer(nn.Module):
    """
    H2-RoPE多模态Transformer
    
    集成H2-RoPE位置编码的完整多模态架构：
    - 支持多种融合策略
    - 灵活的任务头配置
    - 高效的跨模态注意力
    - 消融研究友好
    """
    
    def __init__(self, config: H2MultimodalConfig):
        super().__init__()
        self.config = config
        
        # 初始化子配置
        self._init_subconfigs()
        
        # 文本编码器
        if config.ablation_mode != "vision_only":
            self.text_encoder = self._create_text_encoder()
            
            # 文本投影层
            text_proj_dim = config.text_projection_dim or config.d_model
            self.text_projection = nn.Sequential(
                nn.Linear(self.text_config.d_model, text_proj_dim),
                nn.Dropout(config.projection_dropout)
            )
        
        # 视觉编码器
        if config.ablation_mode != "text_only":
            self.vision_encoder = self._create_vision_encoder()
            
            # 视觉投影层
            vision_proj_dim = config.vision_projection_dim or config.d_model
            self.vision_projection = nn.Sequential(
                nn.Linear(self.vision_config.d_model, vision_proj_dim),
                nn.Dropout(config.projection_dropout)
            )
        
        # 多模态融合层
        if config.fusion_type == MultimodalFusionType.CROSS_ATTENTION and config.ablation_mode != "no_cross_attention":
            self.fusion_layers = nn.ModuleList([
                CrossModalAttention(config)
                for _ in range(config.num_fusion_layers)
            ])
        
        # 池化层
        self._init_pooling_layers()
        
        # 任务头
        self._init_task_heads()
        
        # 对比学习温度参数
        if config.use_learnable_temperature:
            self.logit_scale = nn.Parameter(torch.log(torch.tensor(1 / config.temperature)))
        else:
            self.register_buffer('logit_scale', torch.log(torch.tensor(1 / config.temperature)))
        
        # 初始化权重
        self._init_weights()
    
    def _init_subconfigs(self):
        """初始化子模块配置"""
        if self.config.text_config is None:
            self.text_config = H2TransformerConfig(
                d_model=self.config.d_model,
                max_seq_len=self.config.max_text_len,
                use_flash_attention=self.config.use_flash_attention,
                debug_mode=self.config.debug_mode
            )
        else:
            self.text_config = self.config.text_config
        
        if self.config.vision_config is None:
            self.vision_config = H2ViTConfig(
                d_model=self.config.d_model,
                use_flash_attention=self.config.use_flash_attention,
                debug_mode=self.config.debug_mode
            )
        else:
            self.vision_config = self.config.vision_config
    
    def _create_text_encoder(self):
        """创建文本编码器"""
        # 移除LM head，只需要编码器部分
        text_config = self.text_config
        text_config.num_classes = 0  # 不使用分类头
        
        encoder = H2TransformerForLM(text_config)
        # 移除LM head
        encoder.lm_head = nn.Identity()
        
        return encoder
    
    def _create_vision_encoder(self):
        """创建视觉编码器"""
        # 移除分类头，只需要编码器部分
        vision_config = self.vision_config
        vision_config.num_classes = 0  # 不使用分类头
        
        encoder = H2ViTForClassification(vision_config)
        # 移除分类头
        encoder.classifier = nn.Identity()
        
        return encoder
    
    def _init_pooling_layers(self):
        """初始化池化层"""
        # 文本池化
        if self.config.text_pooling == PoolingStrategy.ATTENTION_POOLING:
            self.text_attention_pool = AttentionPooling(self.config.d_model)
        
        # 视觉池化
        if self.config.vision_pooling == PoolingStrategy.ATTENTION_POOLING:
            self.vision_attention_pool = AttentionPooling(self.config.d_model)
    
    def _init_task_heads(self):
        """初始化任务头"""
        # 分类头
        if self.config.num_classes is not None and self.config.num_classes > 0:
            self.classifier = nn.Linear(self.config.d_model * 2, self.config.num_classes)
        
        # 图文匹配头
        if self.config.enable_image_text_matching:
            self.itm_head = nn.Sequential(
                nn.Linear(self.config.d_model * 2, self.config.d_model),
                nn.GELU(),
                nn.Dropout(self.config.dropout),
                nn.Linear(self.config.d_model, 2)  # match/not_match
            )
    
    def _init_weights(self):
        """初始化权重"""
        def init_module(module):
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=self.config.initializer_range)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.zeros_(module.bias)
                nn.init.ones_(module.weight)
        
        self.apply(init_module)
    
    def encode_text(self,
                   input_ids: Tensor,
                   attention_mask: Optional[Tensor] = None) -> Dict[str, Tensor]:
        """编码文本"""
        if self.config.ablation_mode == "vision_only":
            raise RuntimeError("当前配置不支持文本编码")
        
        # 文本编码
        text_outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        text_features = text_outputs['hidden_states']  # (batch_size, seq_len, d_model)
        
        # 投影
        text_features = self.text_projection(text_features)
        
        # 池化
        if self.config.text_pooling == PoolingStrategy.CLS_TOKEN:
            pooled_text = text_features[:, 0]  # CLS token
        elif self.config.text_pooling == PoolingStrategy.MEAN_POOLING:
            if attention_mask is not None:
                # 考虑掩码的平均池化
                mask_expanded = attention_mask.unsqueeze(-1).expand_as(text_features)
                sum_embeddings = torch.sum(text_features * mask_expanded, dim=1)
                sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
                pooled_text = sum_embeddings / sum_mask
            else:
                pooled_text = text_features.mean(dim=1)
        elif self.config.text_pooling == PoolingStrategy.MAX_POOLING:
            pooled_text = text_features.max(dim=1)[0]
        elif self.config.text_pooling == PoolingStrategy.ATTENTION_POOLING:
            pooled_text = self.text_attention_pool(text_features, attention_mask)
        else:
            raise ValueError(f"不支持的文本池化策略: {self.config.text_pooling}")
        
        return {
            'sequence_features': text_features,
            'pooled_features': pooled_text,
            'attention_mask': attention_mask
        }
    
    def encode_vision(self,
                     pixel_values: Tensor) -> Dict[str, Tensor]:
        """编码视觉"""
        if self.config.ablation_mode == "text_only":
            raise RuntimeError("当前配置不支持视觉编码")
        
        # 视觉编码
        vision_outputs = self.vision_encoder(
            pixel_values,
            return_dict=True
        )
        
        vision_features = vision_outputs['hidden_states']  # (batch_size, num_patches+1, d_model)
        
        # 投影
        vision_features = self.vision_projection(vision_features)
        
        # 池化
        if self.config.vision_pooling == PoolingStrategy.CLS_TOKEN:
            pooled_vision = vision_features[:, 0]  # CLS token
        elif self.config.vision_pooling == PoolingStrategy.MEAN_POOLING:
            pooled_vision = vision_features[:, 1:].mean(dim=1)  # 排除CLS token
        elif self.config.vision_pooling == PoolingStrategy.MAX_POOLING:
            pooled_vision = vision_features[:, 1:].max(dim=1)[0]  # 排除CLS token
        elif self.config.vision_pooling == PoolingStrategy.ATTENTION_POOLING:
            pooled_vision = self.vision_attention_pool(vision_features)
        else:
            raise ValueError(f"不支持的视觉池化策略: {self.config.vision_pooling}")
        
        return {
            'sequence_features': vision_features,
            'pooled_features': pooled_vision
        }
    
    def forward(self,
                input_ids: Optional[Tensor] = None,
                attention_mask: Optional[Tensor] = None,
                pixel_values: Optional[Tensor] = None,
                labels: Optional[Tensor] = None,
                return_loss: bool = True,
                return_dict: bool = True) -> Union[Tensor, Dict[str, Any]]:
        """
        前向传播
        
        Args:
            input_ids: 文本token ID
            attention_mask: 文本注意力掩码
            pixel_values: 图像像素值
            labels: 标签（用于计算损失）
            return_loss: 是否返回损失
            return_dict: 是否返回字典格式
        
        Returns:
            模型输出
        """
        # 编码文本和视觉
        text_outputs = None
        vision_outputs = None
        
        if input_ids is not None and self.config.ablation_mode != "vision_only":
            text_outputs = self.encode_text(input_ids, attention_mask)
        
        if pixel_values is not None and self.config.ablation_mode != "text_only":
            vision_outputs = self.encode_vision(pixel_values)
        
        # 跨模态融合
        if (self.config.fusion_type == MultimodalFusionType.CROSS_ATTENTION and 
            text_outputs is not None and vision_outputs is not None and
            self.config.ablation_mode != "no_cross_attention"):
            
            text_seq_features = text_outputs['sequence_features']
            vision_seq_features = vision_outputs['sequence_features']
            
            for fusion_layer in self.fusion_layers:
                text_seq_features, vision_seq_features = fusion_layer(
                    text_seq_features,
                    vision_seq_features,
                    text_outputs.get('attention_mask'),
                    None  # 视觉没有掩码
                )
            
            # 重新池化融合后的特征
            text_fused = self._pool_sequence_features(text_seq_features, self.config.text_pooling, text_outputs.get('attention_mask'))
            vision_fused = self._pool_sequence_features(vision_seq_features, self.config.vision_pooling, None)
            
        else:
            # 不使用融合
            text_fused = text_outputs['pooled_features'] if text_outputs else None
            vision_fused = vision_outputs['pooled_features'] if vision_outputs else None
        
        # 计算相似度（用于对比学习）
        similarity_scores = None
        if text_fused is not None and vision_fused is not None:
            # 归一化特征
            text_normalized = F.normalize(text_fused, p=2, dim=-1)
            vision_normalized = F.normalize(vision_fused, p=2, dim=-1)
            
            # 计算相似度矩阵
            logit_scale = torch.clamp(self.logit_scale.exp(), max=100)
            similarity_scores = logit_scale * text_normalized @ vision_normalized.T
        
        # 任务头预测
        predictions = {}
        
        # 分类任务
        if hasattr(self, 'classifier') and text_fused is not None and vision_fused is not None:
            combined_features = torch.cat([text_fused, vision_fused], dim=-1)
            predictions['classification_logits'] = self.classifier(combined_features)
        
        # 图文匹配任务
        if hasattr(self, 'itm_head') and text_fused is not None and vision_fused is not None:
            combined_features = torch.cat([text_fused, vision_fused], dim=-1)
            predictions['itm_logits'] = self.itm_head(combined_features)
        
        # 计算损失
        losses = {}
        total_loss = 0
        
        if return_loss and labels is not None:
            # 对比学习损失
            if similarity_scores is not None:
                batch_size = similarity_scores.shape[0]
                targets = torch.arange(batch_size, device=similarity_scores.device)
                
                # 图像到文本
                i2t_loss = F.cross_entropy(similarity_scores.T, targets)
                # 文本到图像
                t2i_loss = F.cross_entropy(similarity_scores, targets)
                
                contrastive_loss = (i2t_loss + t2i_loss) / 2
                losses['contrastive_loss'] = contrastive_loss
                total_loss += contrastive_loss
            
            # 分类损失
            if 'classification_logits' in predictions:
                classification_loss = F.cross_entropy(predictions['classification_logits'], labels)
                losses['classification_loss'] = classification_loss
                total_loss += classification_loss
        
        # 返回结果
        if return_dict:
            result = {
                'text_features': text_fused,
                'vision_features': vision_fused,
                'similarity_scores': similarity_scores,
                'predictions': predictions,
                'losses': losses,
                'loss': total_loss if return_loss else None
            }
            return result
        else:
            outputs = []
            if similarity_scores is not None:
                outputs.append(similarity_scores)
            if return_loss:
                outputs = [total_loss] + outputs
            return tuple(outputs) if len(outputs) > 1 else outputs[0]
    
    def _pool_sequence_features(self,
                              features: Tensor,
                              pooling_strategy: PoolingStrategy,
                              attention_mask: Optional[Tensor] = None) -> Tensor:
        """池化序列特征"""
        if pooling_strategy == PoolingStrategy.CLS_TOKEN:
            return features[:, 0]
        elif pooling_strategy == PoolingStrategy.MEAN_POOLING:
            if attention_mask is not None:
                mask_expanded = attention_mask.unsqueeze(-1).expand_as(features)
                sum_embeddings = torch.sum(features * mask_expanded, dim=1)
                sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
                return sum_embeddings / sum_mask
            else:
                return features.mean(dim=1)
        elif pooling_strategy == PoolingStrategy.MAX_POOLING:
            return features.max(dim=1)[0]
        else:
            raise ValueError(f"不支持的池化策略: {pooling_strategy}")
    
    def get_text_embeddings(self,
                           input_ids: Tensor,
                           attention_mask: Optional[Tensor] = None) -> Tensor:
        """获取文本嵌入（用于检索）"""
        text_outputs = self.encode_text(input_ids, attention_mask)
        return F.normalize(text_outputs['pooled_features'], p=2, dim=-1)
    
    def get_image_embeddings(self, pixel_values: Tensor) -> Tensor:
        """获取图像嵌入（用于检索）"""
        vision_outputs = self.encode_vision(pixel_values)
        return F.normalize(vision_outputs['pooled_features'], p=2, dim=-1)
    
    def compute_similarity(self,
                          text_embeddings: Tensor,
                          image_embeddings: Tensor) -> Tensor:
        """计算文本-图像相似度"""
        logit_scale = torch.clamp(self.logit_scale.exp(), max=100)
        return logit_scale * text_embeddings @ image_embeddings.T
    
    def extra_repr(self) -> str:
        """模块字符串表示"""
        return (f'd_model={self.config.d_model}, '
                f'fusion_type={self.config.fusion_type.value}, '
                f'num_fusion_layers={self.config.num_fusion_layers}, '
                f'text_pooling={self.config.text_pooling.value}, '
                f'vision_pooling={self.config.vision_pooling.value}')