"""
方案B: 多模态融合模型

结合视频时空特征和应力应变时序特征进行风险预测。
考虑到数据量小（4个视频），我们采用：
1. 预训练的3D CNN提取视频特征
2. 轻量级LSTM处理传感器数据
3. 注意力机制融合两个模态
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List
import numpy as np
import logging

logger = logging.getLogger(__name__)


class VideoEncoder(nn.Module):
    """
    视频编码器 - 使用(2+1)D卷积轻量级网络
    比完整3D CNN参数量少，适合小样本
    """
    
    def __init__(self, input_dim: int = 3, hidden_dim: int = 128, output_dim: int = 256):
        super().__init__()
        
        # (2+1)D卷积: 空间卷积 + 时间卷积分离
        self.conv1 = nn.Sequential(
            # 空间卷积
            nn.Conv3d(input_dim, 32, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            # 时间卷积
            nn.Conv3d(32, 32, kernel_size=(3, 1, 1), padding=(1, 0, 0)),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d((1, 2, 2))
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 64, kernel_size=(3, 1, 1), padding=(1, 0, 0)),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d((2, 2, 2))
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.Conv3d(128, hidden_dim, kernel_size=(3, 1, 1), padding=(1, 0, 0)),
            nn.BatchNorm3d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((4, 4, 4))
        )
        
        # 特征投影
        self.fc = nn.Linear(hidden_dim * 4 * 4 * 4, output_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, T, H, W] - 视频片段
        Returns:
            [B, output_dim] - 视频特征
        """
        x = self.conv1(x)  # [B, 32, T, H/2, W/2]
        x = self.conv2(x)  # [B, 64, T/2, H/4, W/4]
        x = self.conv3(x)  # [B, hidden_dim, 4, 4, 4]
        
        x = x.flatten(1)
        x = self.fc(x)
        
        return x


class SensorEncoder(nn.Module):
    """
    传感器数据编码器 - LSTM
    处理应力应变时间序列
    """
    
    def __init__(
        self, 
        input_dim: int = 2,  # displacement, force
        hidden_dim: int = 64,
        num_layers: int = 2,
        output_dim: int = 128
    ):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # 双向LSTM，所以维度是 hidden_dim * 2
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, input_dim] - 传感器序列
        Returns:
            [B, output_dim] - 传感器特征
        """
        # LSTM
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # 使用最后时刻的隐状态
        # hidden: [num_layers*2, B, hidden_dim]
        hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)  # [B, hidden_dim*2]
        
        output = self.fc(hidden)
        
        return output


class CrossModalAttention(nn.Module):
    """
    跨模态注意力融合
    让视频特征和传感器特征相互关注
    """
    
    def __init__(self, video_dim: int = 256, sensor_dim: int = 128, hidden_dim: int = 128):
        super().__init__()
        
        # 视频到传感器的注意力
        self.video_query = nn.Linear(video_dim, hidden_dim)
        self.sensor_key = nn.Linear(sensor_dim, hidden_dim)
        self.sensor_value = nn.Linear(sensor_dim, hidden_dim)
        
        # 传感器到视频的注意力
        self.sensor_query = nn.Linear(sensor_dim, hidden_dim)
        self.video_key = nn.Linear(video_dim, hidden_dim)
        self.video_value = nn.Linear(video_dim, hidden_dim)
        
        self.scale = hidden_dim ** -0.5
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )
        
    def forward(self, video_feat: torch.Tensor, sensor_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            video_feat: [B, video_dim]
            sensor_feat: [B, sensor_dim]
        Returns:
            [B, hidden_dim] - 融合特征
        """
        B = video_feat.size(0)
        
        # 视频到传感器的注意力
        Q_v = self.video_query(video_feat).unsqueeze(1)  # [B, 1, H]
        K_s = self.sensor_key(sensor_feat).unsqueeze(1)  # [B, 1, H]
        V_s = self.sensor_value(sensor_feat).unsqueeze(1)  # [B, 1, H]
        
        attn_vs = torch.bmm(Q_v, K_s.transpose(1, 2)) * self.scale
        attn_vs = F.softmax(attn_vs, dim=-1)
        out_vs = torch.bmm(attn_vs, V_s).squeeze(1)  # [B, H]
        
        # 传感器到视频的注意力
        Q_s = self.sensor_query(sensor_feat).unsqueeze(1)
        K_v = self.video_key(video_feat).unsqueeze(1)
        V_v = self.video_value(video_feat).unsqueeze(1)
        
        attn_sv = torch.bmm(Q_s, K_v.transpose(1, 2)) * self.scale
        attn_sv = F.softmax(attn_sv, dim=-1)
        out_sv = torch.bmm(attn_sv, V_v).squeeze(1)  # [B, H]
        
        # 融合
        fused = torch.cat([out_vs, out_sv], dim=1)
        output = self.fusion(fused)
        
        return output


class MultimodalRiskPredictor(nn.Module):
    """
    多模态风险预测器
    """
    
    def __init__(
        self,
        video_input_dim: int = 3,
        sensor_input_dim: int = 2,
        video_hidden_dim: int = 128,
        sensor_hidden_dim: int = 64,
        fusion_dim: int = 128,
        num_classes: int = 4,  # 4个风险等级
        num_sensor_layers: int = 2
    ):
        super().__init__()
        
        self.video_encoder = VideoEncoder(
            input_dim=video_input_dim,
            hidden_dim=video_hidden_dim,
            output_dim=fusion_dim * 2
        )
        
        self.sensor_encoder = SensorEncoder(
            input_dim=sensor_input_dim,
            hidden_dim=sensor_hidden_dim,
            num_layers=num_sensor_layers,
            output_dim=fusion_dim
        )
        
        self.cross_attention = CrossModalAttention(
            video_dim=fusion_dim * 2,
            sensor_dim=fusion_dim,
            hidden_dim=fusion_dim
        )
        
        # 风险预测头
        self.risk_head = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(fusion_dim, 1),
            nn.Sigmoid()  # 输出0-1的风险值
        )
        
        # 分类头（可选）
        self.class_head = nn.Linear(fusion_dim, num_classes)
        
    def forward(
        self, 
        video: torch.Tensor, 
        sensor: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            video: [B, C, T, H, W]
            sensor: [B, T, F] (F为特征数，如位移、力)
        Returns:
            dict with 'risk_score', 'risk_class', 'features'
        """
        # 编码
        video_feat = self.video_encoder(video)  # [B, fusion_dim*2]
        sensor_feat = self.sensor_encoder(sensor)  # [B, fusion_dim]
        
        # 跨模态融合
        fused_feat = self.cross_attention(video_feat, sensor_feat)  # [B, fusion_dim]
        
        # 预测
        risk_score = self.risk_head(fused_feat)  # [B, 1]
        risk_class = self.class_head(fused_feat)  # [B, num_classes]
        
        return {
            'risk_score': risk_score.squeeze(-1),  # [B]
            'risk_class': risk_class,
            'video_feat': video_feat,
            'sensor_feat': sensor_feat,
            'fused_feat': fused_feat
        }


class SimpleVideoOnlyRiskPredictor(nn.Module):
    """
    简化版 - 仅使用视频
    当传感器数据不可用时使用
    """
    
    def __init__(
        self,
        input_dim: int = 3,
        hidden_dim: int = 128,
        num_classes: int = 4
    ):
        super().__init__()
        
        self.video_encoder = VideoEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim
        )
        
        self.risk_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        self.class_head = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, video: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            video: [B, C, T, H, W]
        """
        feat = self.video_encoder(video)
        risk = self.risk_head(feat)
        cls = self.class_head(feat)
        
        return {
            'risk_score': risk.squeeze(-1),
            'risk_class': cls,
            'features': feat
        }


# ============ 数据预处理工具 ============

def extract_video_clips(
    frames: np.ndarray,
    clip_length: int = 16,
    stride: int = 8
) -> List[np.ndarray]:
    """
    将视频分割为重叠的片段
    
    Args:
        frames: [T, H, W, C]
        clip_length: 片段长度
        stride: 步长
    """
    clips = []
    T = len(frames)
    
    for start in range(0, T - clip_length + 1, stride):
        clip = frames[start:start + clip_length]
        clips.append(clip)
        
    return clips


def normalize_video(frames: np.ndarray) -> np.ndarray:
    """视频归一化"""
    # 归一化到 [0, 1]
    frames = frames.astype(np.float32) / 255.0
    
    # ImageNet标准化
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    frames = (frames - mean) / std
    
    return frames


def prepare_batch(
    video_clips: List[np.ndarray],
    sensor_data: Optional[np.ndarray] = None
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    准备批次数据
    
    Args:
        video_clips: 视频片段列表，每个 [T, H, W, C]
        sensor_data: 传感器数据 [T, F]
    """
    # 处理视频
    processed_clips = []
    for clip in video_clips:
        clip = normalize_video(clip)  # [T, H, W, C]
        clip = np.transpose(clip, (3, 0, 1, 2))  # [C, T, H, W]
        processed_clips.append(clip)
    
    video_tensor = torch.FloatTensor(np.stack(processed_clips))
    
    # 处理传感器
    if sensor_data is not None:
        # 对应每个视频片段提取传感器片段
        sensor_tensors = []
        for i, clip in enumerate(video_clips):
            start_idx = i * 8  # 假设stride=8
            end_idx = start_idx + 16
            if end_idx <= len(sensor_data):
                sensor_clip = sensor_data[start_idx:end_idx]
            else:
                # 填充
                sensor_clip = np.pad(
                    sensor_data[start_idx:], 
                    ((0, end_idx - len(sensor_data)), (0, 0)),
                    mode='edge'
                )
            sensor_tensors.append(sensor_clip)
        
        sensor_tensor = torch.FloatTensor(np.stack(sensor_tensors))
    else:
        sensor_tensor = None
    
    return video_tensor, sensor_tensor
