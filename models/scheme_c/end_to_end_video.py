"""
方案C: 端到端视频风险预测

直接使用视频预测风险等级，不经过显式的位移估计。
考虑到小样本问题，我们采用：
1. 自监督预训练（MAE风格）利用无标注数据学习特征
2. 轻量级Transformer处理时序
3. 风险回归+分类双任务
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import numpy as np
import logging

logger = logging.getLogger(__name__)


class PatchEmbedding(nn.Module):
    """
    将视频分割为时空patch并嵌入
    """
    
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        tubelet_size: int = 2,
        in_channels: int = 3,
        embed_dim: int = 192
    ):
        super().__init__()
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size
        
        self.num_patches_per_frame = (img_size // patch_size) ** 2
        
        # 3D卷积进行patch嵌入
        self.proj = nn.Conv3d(
            in_channels,
            embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, T, H, W]
        Returns:
            [B, N, D] 其中N是patch数量
        """
        B, C, T, H, W = x.shape
        
        # 3D卷积
        x = self.proj(x)  # [B, D, T', H', W']
        
        # 展平为序列
        x = x.flatten(2)  # [B, D, N]
        x = x.transpose(1, 2)  # [B, N, D]
        
        return x


class MultiHeadAttention(nn.Module):
    """多头自注意力"""
    
    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, C = x.shape
        
        # QKV
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, N, D]
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # 注意力
        attn = (q @ k.transpose(-2, -1)) * self.scale
        
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float('-inf'))
        
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        
        return x


class TransformerBlock(nn.Module):
    """Transformer编码块"""
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads, dropout)
        
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class VideoTransformer(nn.Module):
    """
    视频Transformer主干
    类似TimeSformer的轻量级版本
    """
    
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        tubelet_size: int = 2,
        in_channels: int = 3,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        num_frames: int = 16
    ):
        super().__init__()
        
        self.patch_embed = PatchEmbedding(
            img_size, patch_size, tubelet_size,
            in_channels, embed_dim
        )
        
        num_patches = (img_size // patch_size) ** 2 * (num_frames // tubelet_size)
        
        # 位置编码
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        self.dropout = nn.Dropout(dropout)
        
        # Transformer块
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        
        # 初始化
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, T, H, W]
        Returns:
            [B, embed_dim] - CLS token特征
        """
        B = x.shape[0]
        
        # Patch embedding
        x = self.patch_embed(x)  # [B, N, D]
        
        # 添加CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # [B, N+1, D]
        
        # 添加位置编码
        x = x + self.pos_embed
        x = self.dropout(x)
        
        # Transformer
        for block in self.blocks:
            x = block(x)
        
        x = self.norm(x)
        
        # 返回CLS token
        return x[:, 0]


class VideoMAEEncoder(nn.Module):
    """
    基于MAE的自监督视频编码器
    用于预训练提取特征
    """
    
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        tubelet_size: int = 2,
        in_channels: int = 3,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 8,
        decoder_embed_dim: int = 96,
        decoder_depth: int = 4,
        mask_ratio: float = 0.75,
        num_frames: int = 16
    ):
        super().__init__()
        
        self.mask_ratio = mask_ratio
        
        # 编码器
        self.patch_embed = PatchEmbedding(
            img_size, patch_size, tubelet_size,
            in_channels, embed_dim
        )
        
        num_patches = (img_size // patch_size) ** 2 * (num_frames // tubelet_size)
        
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        
        self.encoder_blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, dropout=0.1)
            for _ in range(depth)
        ])
        
        self.encoder_norm = nn.LayerNorm(embed_dim)
        
        # 解码器（仅用于预训练）
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches, decoder_embed_dim))
        
        self.decoder_blocks = nn.ModuleList([
            TransformerBlock(decoder_embed_dim, num_heads=4, dropout=0.1)
            for _ in range(decoder_depth)
        ])
        
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        self.decoder_pred = nn.Linear(
            decoder_embed_dim,
            tubelet_size * patch_size * patch_size * in_channels
        )
        
        # 初始化
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)
        
    def random_masking(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        随机掩码patch
        
        Returns:
            x_masked: 保留的patch
            mask: 掩码指示 [B, N]
            ids_restore: 恢复顺序的索引
        """
        B, N, D = x.shape
        len_keep = int(N * (1 - self.mask_ratio))
        
        # 随机打乱
        noise = torch.rand(B, N, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        
        # 保留前len_keep个
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
        
        # 生成掩码
        mask = torch.ones([B, N], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        
        return x_masked, mask, ids_restore
    
    def forward_encoder(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """编码器前向"""
        x = self.patch_embed(x)
        x = x + self.pos_embed
        
        # 掩码
        x, mask, ids_restore = self.random_masking(x)
        
        # Transformer
        for block in self.encoder_blocks:
            x = block(x)
        
        x = self.encoder_norm(x)
        
        return x, mask, ids_restore
    
    def forward_decoder(
        self, 
        x: torch.Tensor, 
        ids_restore: torch.Tensor
    ) -> torch.Tensor:
        """解码器前向"""
        x = self.decoder_embed(x)
        
        # 添加掩码token
        mask_tokens = self.mask_token.expand(x.shape[0], ids_restore.shape[1] - x.shape[1], -1)
        x_ = torch.cat([x, mask_tokens], dim=1)
        x = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, x.shape[2]))
        
        # 添加位置编码
        x = x + self.decoder_pos_embed
        
        # Decoder transformer
        for block in self.decoder_blocks:
            x = block(x)
        
        x = self.decoder_norm(x)
        x = self.decoder_pred(x)
        
        return x
    
    def forward_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """计算重建损失"""
        # 归一化目标
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, keepdim=True)
        target_norm = (target - mean) / (var + 1e-6) ** 0.5
        
        # 只计算掩码部分的损失
        loss = (pred - target_norm) ** 2
        loss = loss.mean(dim=-1)
        loss = (loss * mask).sum() / mask.sum()
        
        return loss
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        完整前向（用于预训练）
        """
        latent, mask, ids_restore = self.forward_encoder(x)
        pred = self.forward_decoder(latent, ids_restore)
        
        # 准备目标
        target = self.patchify(x)
        loss = self.forward_loss(pred, target, mask)
        
        return {
            'loss': loss,
            'pred': pred,
            'mask': mask
        }
    
    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """将视频转换为patch"""
        B, C, T, H, W = x.shape
        p = 16  # patch_size
        t = 2   # tubelet_size
        
        x = x.reshape(B, C, T//t, t, H//p, p, W//p, p)
        x = x.permute(0, 2, 4, 6, 3, 5, 7, 1)
        x = x.reshape(B, -1, t * p * p * C)
        
        return x


class EndToEndRiskPredictor(nn.Module):
    """
    端到端风险预测器
    使用预训练的Video Transformer
    """
    
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        tubelet_size: int = 2,
        in_channels: int = 3,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 8,
        num_frames: int = 16,
        num_classes: int = 4,
        dropout: float = 0.3
    ):
        super().__init__()
        
        # 视频编码器
        self.backbone = VideoTransformer(
            img_size, patch_size, tubelet_size,
            in_channels, embed_dim, depth, num_heads,
            dropout=dropout, num_frames=num_frames
        )
        
        # 风险预测头
        self.risk_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # 分类头
        self.class_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes)
        )
        
        # 时序聚合（用于处理多个clip）
        self.temporal_attn = nn.MultiheadAttention(embed_dim, num_heads=4, dropout=dropout)
        
    def forward_clip(self, clip: torch.Tensor) -> Dict[str, torch.Tensor]:
        """处理单个clip"""
        feat = self.backbone(clip)  # [B, D]
        
        risk = self.risk_head(feat).squeeze(-1)  # [B]
        logits = self.class_head(feat)  # [B, num_classes]
        
        return {
            'risk_score': risk,
            'risk_logits': logits,
            'features': feat
        }
    
    def forward(
        self, 
        clips: torch.Tensor,
        aggregate: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            clips: [B, N_clips, C, T, H, W] 或 [B, C, T, H, W]
            aggregate: 是否聚合多个clip的结果
        """
        if clips.dim() == 5:
            # 单个clip
            return self.forward_clip(clips)
        
        # 多个clips
        B, N, C, T, H, W = clips.shape
        clips_flat = clips.view(B * N, C, T, H, W)
        
        # 提取每个clip的特征
        feats = self.backbone(clips_flat)  # [B*N, D]
        feats = feats.view(B, N, -1)  # [B, N, D]
        
        # 时序注意力聚合
        if aggregate:
            feats_transposed = feats.transpose(0, 1)  # [N, B, D]
            aggregated, _ = self.temporal_attn(
                feats_transposed, feats_transposed, feats_transposed
            )
            aggregated = aggregated.mean(dim=0)  # [B, D]
            
            risk = self.risk_head(aggregated).squeeze(-1)
            logits = self.class_head(aggregated)
        else:
            risks = []
            logits_list = []
            for i in range(N):
                r = self.risk_head(feats[:, i]).squeeze(-1)
                l = self.class_head(feats[:, i])
                risks.append(r)
                logits_list.append(l)
            risk = torch.stack(risks, dim=1).mean(dim=1)  # [B]
            logits = torch.stack(logits_list, dim=1).mean(dim=1)  # [B, C]
        
        return {
            'risk_score': risk,
            'risk_logits': logits,
            'clip_features': feats
        }


# ============ 训练工具 ============

def create_synthetic_data(
    num_samples: int = 100,
    num_frames: int = 16,
    img_size: int = 224
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    创建合成数据用于预训练
    模拟橡皮条拉伸过程
    """
    videos = []
    labels = []
    
    for _ in range(num_samples):
        # 随机生成拉伸程度
        stretch_ratio = np.random.uniform(0, 1)
        
        # 创建模拟视频（渐变的灰度值模拟拉伸）
        video = np.zeros((num_frames, 3, img_size, img_size), dtype=np.float32)
        
        for t in range(num_frames):
            # 模拟橡皮条从短变长的过程
            progress = t / num_frames
            current_stretch = stretch_ratio * progress
            
            # 创建渐变图像
            center_y = img_size // 2
            height = int(img_size * (0.3 + current_stretch * 0.5))
            y_start = center_y - height // 2
            y_end = center_y + height // 2
            
            intensity = 0.5 + current_stretch * 0.3
            video[t, :, y_start:y_end, :] = intensity
        
        videos.append(video)
        labels.append(stretch_ratio)
    
    return torch.FloatTensor(np.stack(videos)), torch.FloatTensor(labels)
