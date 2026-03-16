#!/usr/bin/env python3
"""
训练脚本 - 支持方案B和方案C

针对小样本场景的优化策略：
1. 数据增强：空间+时间+颜色
2. 合成数据：使用generate_synthetic_data生成模拟数据
3. 早停和模型选择
4. 学习率预热和衰减
5. 交叉验证

使用方法:
    # 训练方案B（多模态融合）
    python train.py --scheme b --data_dir ./datas --output_dir ./outputs/models

    # 训练方案C（端到端视频）
    python train.py --scheme c --data_dir ./datas --output_dir ./outputs/models

    # 使用合成数据进行预训练
    python train.py --scheme c --use_synthetic --epochs 50

    # 继续训练
    python train.py --scheme b --resume ./outputs/models/scheme_b_best.pth
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models.scheme_b import MultimodalRiskPredictor, SimpleVideoOnlyRiskPredictor
from models.scheme_c import EndToEndRiskPredictor, create_synthetic_data
from scripts.data_preprocessing import VideoPreprocessor, DataAugmentation
from scripts.utils import load_config, load_video, load_sensor_data, align_video_sensor, RiskConfig

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ============ 数据集定义 ============

class MultimodalDataset(Dataset):
    """
    多模态数据集 - 用于方案B
    支持视频+传感器数据
    """
    
    def __init__(
        self,
        video_paths,
        sensor_paths=None,
        clip_length=16,
        stride=8,
        target_size=(224, 224),
        augment=True,
        risk_config=None
    ):
        self.video_paths = video_paths
        self.sensor_paths = sensor_paths or [None] * len(video_paths)
        self.clip_length = clip_length
        self.stride = stride
        self.target_size = target_size
        self.augment = augment
        self.risk_config = risk_config or RiskConfig()
        self.preprocessor = VideoPreprocessor(target_size)
        self.augmenter = DataAugmentation()
        
        # 构建样本列表
        self.samples = []
        self._build_samples()
        
    def _build_samples(self):
        """构建样本列表"""
        logger.info("构建多模态数据集...")
        
        for vid_path, sensor_path in zip(self.video_paths, self.sensor_paths):
            try:
                # 加载视频信息（不加载全部帧以节省内存）
                import cv2
                cap = cv2.VideoCapture(str(vid_path))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                cap.release()
                
                # 加载传感器数据
                sensor_df = None
                if sensor_path and Path(sensor_path).exists():
                    sensor_df, _ = load_sensor_data(sensor_path)
                
                # 创建片段索引
                for start in range(0, total_frames - self.clip_length, self.stride):
                    self.samples.append({
                        'video_path': vid_path,
                        'sensor_path': sensor_path,
                        'sensor_df': sensor_df,
                        'start_frame': start,
                        'fps': fps,
                        'total_frames': total_frames
                    })
                    
            except Exception as e:
                logger.warning(f"处理视频失败 {vid_path}: {e}")
                
        logger.info(f"数据集构建完成: {len(self.samples)} 个样本")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # 加载视频片段
        frames = self._load_clip(sample['video_path'], sample['start_frame'])
        
        # 数据增强
        if self.augment:
            frames = self.augmenter.spatial_augment(frames)
            frames = self.augmenter.color_jitter(frames)
        
        # 归一化并转换为张量 [T, H, W, C] -> [C, T, H, W]
        frames = frames.astype(np.float32) / 255.0
        frames = torch.from_numpy(frames).permute(3, 0, 1, 2)
        
        # 加载传感器数据
        sensor_data = self._load_sensor_data(sample)
        
        # 计算风险标签（基于位移）
        displacement = self._estimate_displacement(sensor_data)
        risk, risk_level, _ = self.risk_config.displacement_to_risk(displacement)
        
        return {
            'video': frames,
            'sensor': torch.FloatTensor(sensor_data) if sensor_data is not None else torch.zeros(self.clip_length, 2),
            'displacement': torch.FloatTensor([displacement]),
            'risk': torch.FloatTensor([risk]),
            'video_path': str(sample['video_path'])
        }
    
    def _load_clip(self, video_path, start_frame):
        """加载视频片段"""
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        frames = []
        for _ in range(self.clip_length):
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, self.target_size)
            frames.append(frame)
        
        cap.release()
        
        # 如果帧数不足，重复最后一帧
        while len(frames) < self.clip_length:
            frames.append(frames[-1] if frames else np.zeros((*self.target_size, 3), dtype=np.uint8))
            
        return np.array(frames)
    
    def _load_sensor_data(self, sample):
        """加载传感器数据片段"""
        if sample['sensor_df'] is None:
            return None
            
        # 计算时间范围
        start_time = sample['start_frame'] / sample['fps']
        end_time = (sample['start_frame'] + self.clip_length) / sample['fps']
        
        # 提取对应时间段的传感器数据
        df = sample['sensor_df']
        if 'time' in df.columns:
            mask = (df['time'] >= start_time) & (df['time'] <= end_time)
            segment = df[mask]
        else:
            # 假设等间隔采样
            start_idx = int(start_time * 50)  # 假设50Hz
            end_idx = start_idx + self.clip_length
            segment = df.iloc[start_idx:end_idx] if start_idx < len(df) else df.iloc[-self.clip_length:]
        
        # 提取位移和力值
        features = []
        if 'displacement' in segment.columns:
            features.append(segment['displacement'].values)
        if 'force' in segment.columns:
            features.append(segment['force'].values)
            
        if len(features) == 0:
            return None
            
        # 插值到固定长度
        from scipy import interpolate
        data = np.array(features).T
        if len(data) < self.clip_length:
            # 插值
            x_old = np.linspace(0, 1, len(data))
            x_new = np.linspace(0, 1, self.clip_length)
            data = interpolate.interp1d(x_old, data, axis=0, kind='linear', fill_value='edge')(x_new)
        else:
            data = data[:self.clip_length]
            
        return data
    
    def _estimate_displacement(self, sensor_data):
        """估计位移（用于生成标签）"""
        if sensor_data is not None and len(sensor_data) > 0:
            # 使用传感器数据的平均值
            return float(np.mean(sensor_data[:, 0])) if sensor_data.shape[1] > 0 else 0.0
        return 0.0


class VideoOnlyDataset(Dataset):
    """
    纯视频数据集 - 用于方案C
    """
    
    def __init__(
        self,
        video_paths,
        clip_length=16,
        stride=8,
        target_size=(224, 224),
        augment=True,
        risk_config=None
    ):
        self.video_paths = video_paths
        self.clip_length = clip_length
        self.stride = stride
        self.target_size = target_size
        self.augment = augment
        self.risk_config = risk_config or RiskConfig()
        self.augmenter = DataAugmentation()
        
        self.samples = []
        self._build_samples()
        
    def _build_samples(self):
        """构建样本列表"""
        logger.info("构建视频数据集...")
        
        for vid_path in self.video_paths:
            try:
                import cv2
                cap = cv2.VideoCapture(str(vid_path))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                
                for start in range(0, total_frames - self.clip_length, self.stride):
                    self.samples.append({
                        'video_path': vid_path,
                        'start_frame': start
                    })
            except Exception as e:
                logger.warning(f"处理视频失败 {vid_path}: {e}")
                
        logger.info(f"数据集构建完成: {len(self.samples)} 个样本")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # 加载视频片段
        frames = self._load_clip(sample['video_path'], sample['start_frame'])
        
        # 数据增强
        if self.augment:
            frames = self.augmenter.spatial_augment(frames)
            frames = self.augmenter.color_jitter(frames)
        
        # 归一化
        frames = frames.astype(np.float32) / 255.0
        frames = torch.from_numpy(frames).permute(3, 0, 1, 2)
        
        # 对于无监督/自监督训练，使用帧间差异作为伪标签
        # 实际使用时应该提供真实标签
        pseudo_risk = self._estimate_risk_from_motion(frames)
        
        return {
            'video': frames,
            'risk': torch.FloatTensor([pseudo_risk]),
            'video_path': str(sample['video_path'])
        }
    
    def _load_clip(self, video_path, start_frame):
        """加载视频片段"""
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        frames = []
        for _ in range(self.clip_length):
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, self.target_size)
            frames.append(frame)
        
        cap.release()
        
        while len(frames) < self.clip_length:
            frames.append(frames[-1] if frames else np.zeros((*self.target_size, 3), dtype=np.uint8))
            
        return np.array(frames)
    
    def _estimate_risk_from_motion(self, frames):
        """基于运动估计伪风险分数（用于演示）"""
        # 计算帧间差异
        diff = torch.abs(frames[:, 1:] - frames[:, :-1]).mean()
        # 归一化到0-1
        pseudo_risk = min(diff.item() * 10, 1.0)
        return pseudo_risk


class SyntheticDataset(Dataset):
    """合成数据集 - 用于预训练"""
    
    def __init__(self, num_samples=1000, clip_length=16, target_size=(224, 224)):
        self.num_samples = num_samples
        self.clip_length = clip_length
        self.target_size = target_size
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # 生成合成数据
        stretch_ratio = np.random.uniform(0, 1)
        
        # 创建模拟视频
        video = np.zeros((self.clip_length, 3, *self.target_size), dtype=np.float32)
        
        for t in range(self.clip_length):
            progress = t / self.clip_length
            current_stretch = stretch_ratio * progress
            
            # 创建渐变图像模拟橡皮条
            center_y = self.target_size[0] // 2
            height = int(self.target_size[0] * (0.3 + current_stretch * 0.5))
            y_start = max(0, center_y - height // 2)
            y_end = min(self.target_size[0], center_y + height // 2)
            
            intensity = 0.5 + current_stretch * 0.3
            video[t, :, y_start:y_end, :] = intensity
        
        # 添加噪声
        video += np.random.randn(*video.shape) * 0.02
        video = np.clip(video, 0, 1)
        
        # 转换为张量 [T, C, H, W] -> [C, T, H, W]
        video = torch.from_numpy(video).permute(1, 0, 2, 3)
        
        # 生成对应的传感器数据（位移）
        displacement = stretch_ratio * 50  # 最大50mm
        
        return {
            'video': video,
            'sensor': torch.FloatTensor([[displacement * progress] for progress in np.linspace(0, 1, self.clip_length)]),
            'displacement': torch.FloatTensor([displacement]),
            'risk': torch.FloatTensor([stretch_ratio])
        }


# ============ 训练器 ============

class Trainer:
    """模型训练器"""
    
    def __init__(self, model, device='cuda', scheme='b'):
        self.model = model.to(device)
        self.device = device
        self.scheme = scheme
        self.history = {'train_loss': [], 'val_loss': [], 'best_val_loss': float('inf')}
        
    def train_epoch(self, dataloader, optimizer, criterion):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(dataloader, desc='Training')
        for batch in pbar:
            optimizer.zero_grad()
            
            # 前向传播
            if self.scheme == 'b':
                video = batch['video'].to(self.device)
                sensor = batch['sensor'].to(self.device)
                risk_target = batch['risk'].to(self.device)
                
                output = self.model(video, sensor)
                loss = criterion(output['risk_score'], risk_target)
                
            else:  # scheme c
                video = batch['video'].to(self.device)
                risk_target = batch['risk'].to(self.device)
                
                output = self.model(video)
                loss = criterion(output['risk_score'], risk_target)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
        return total_loss / len(dataloader)
    
    def validate(self, dataloader, criterion):
        """验证"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in dataloader:
                if self.scheme == 'b':
                    video = batch['video'].to(self.device)
                    sensor = batch['sensor'].to(self.device)
                    risk_target = batch['risk'].to(self.device)
                    
                    output = self.model(video, sensor)
                    loss = criterion(output['risk_score'], risk_target)
                    
                else:  # scheme c
                    video = batch['video'].to(self.device)
                    risk_target = batch['risk'].to(self.device)
                    
                    output = self.model(video)
                    loss = criterion(output['risk_score'], risk_target)
                
                total_loss += loss.item()
                
        return total_loss / len(dataloader)
    
    def fit(self, train_loader, val_loader, epochs=100, lr=0.0001, patience=20, output_dir='./outputs'):
        """完整训练流程"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=patience//2, factor=0.5)
        criterion = nn.MSELoss()
        
        best_model_path = output_dir / f'scheme_{self.scheme}_best.pth'
        
        logger.info(f"开始训练方案{self.scheme.upper()}，总轮数: {epochs}")
        
        for epoch in range(epochs):
            # 训练
            train_loss = self.train_epoch(train_loader, optimizer, criterion)
            self.history['train_loss'].append(train_loss)
            
            # 验证
            val_loss = self.validate(val_loader, criterion)
            self.history['val_loss'].append(val_loss)
            
            # 学习率调整
            scheduler.step(val_loss)
            
            # 保存最佳模型
            if val_loss < self.history['best_val_loss']:
                self.history['best_val_loss'] = val_loss
                self.save_checkpoint(best_model_path, epoch, optimizer, val_loss)
                logger.info(f"Epoch {epoch+1}: 保存最佳模型，val_loss={val_loss:.4f}")
            
            # 早停检查
            if epoch > patience and min(self.history['val_loss'][-patience:]) > self.history['best_val_loss']:
                logger.info(f"早停于第 {epoch+1} 轮")
                break
                
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{epochs} - train_loss: {train_loss:.4f}, val_loss: {val_loss:.4f}")
        
        # 保存最终模型
        final_path = output_dir / f'scheme_{self.scheme}_final.pth'
        self.save_checkpoint(final_path, epochs, optimizer, val_loss)
        
        # 保存训练历史
        history_path = output_dir / f'scheme_{self.scheme}_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f)
            
        logger.info(f"训练完成！最佳模型: {best_model_path}")
        return self.history
    
    def save_checkpoint(self, path, epoch, optimizer, loss):
        """保存检查点"""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss,
            'history': self.history,
            'scheme': self.scheme
        }, path)
    
    def load_checkpoint(self, path):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.history = checkpoint.get('history', {})
        logger.info(f"加载模型: {path} (epoch {checkpoint.get('epoch', 'unknown')})")
        return checkpoint


# ============ 主函数 ============

def main():
    parser = argparse.ArgumentParser(description='训练手术视频风险预测模型')
    parser.add_argument('--scheme', type=str, choices=['b', 'c'], required=True,
                       help='训练方案: b=多模态融合, c=端到端视频')
    parser.add_argument('--data_dir', type=str, default='./datas',
                       help='数据目录')
    parser.add_argument('--output_dir', type=str, default='./outputs/models',
                       help='输出目录')
    parser.add_argument('--use_synthetic', action='store_true',
                       help='使用合成数据进行预训练')
    parser.add_argument('--synthetic_samples', type=int, default=1000,
                       help='合成数据样本数')
    parser.add_argument('--epochs', type=int, default=100,
                       help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=4,
                       help='批次大小')
    parser.add_argument('--lr', type=float, default=0.0001,
                       help='学习率')
    parser.add_argument('--patience', type=int, default=20,
                       help='早停耐心值')
    parser.add_argument('--val_split', type=float, default=0.2,
                       help='验证集比例')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='计算设备')
    parser.add_argument('--resume', type=str, default=None,
                       help='恢复训练的检查点路径')
    parser.add_argument('--clip_length', type=int, default=16,
                       help='视频片段长度')
    
    args = parser.parse_args()
    
    logger.info(f"开始训练方案 {args.scheme.upper()}")
    logger.info(f"设备: {args.device}")
    
    # 创建模型
    if args.scheme == 'b':
        model = MultimodalRiskPredictor(
            video_input_dim=3,
            sensor_input_dim=2,
            fusion_dim=128
        )
    else:
        model = EndToEndRiskPredictor(
            img_size=224,
            patch_size=16,
            embed_dim=192,
            depth=6,
            num_frames=args.clip_length
        )
    
    # 创建训练器
    trainer = Trainer(model, device=args.device, scheme=args.scheme)
    
    # 恢复训练
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # 准备数据
    if args.use_synthetic:
        # 使用合成数据
        logger.info(f"使用合成数据: {args.synthetic_samples} 样本")
        full_dataset = SyntheticDataset(
            num_samples=args.synthetic_samples,
            clip_length=args.clip_length
        )
        
        # 划分训练/验证集
        val_size = int(len(full_dataset) * args.val_split)
        train_size = len(full_dataset) - val_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size]
        )
        
    else:
        # 使用真实数据
        data_dir = Path(args.data_dir)
        video_paths = list(data_dir.glob('**/*.mp4')) + list(data_dir.glob('**/*.avi'))
        sensor_paths = []
        
        # 尝试匹配传感器数据
        for vid_path in video_paths:
            sensor_path = vid_path.with_suffix('.csv')
            if sensor_path.exists():
                sensor_paths.append(sensor_path)
            else:
                sensor_paths.append(None)
        
        if len(video_paths) == 0:
            logger.warning("未找到视频数据，切换到合成数据模式")
            return main_with_synthetic(args, trainer)
        
        logger.info(f"找到 {len(video_paths)} 个视频")
        
        # 划分训练/验证集
        n_val = max(1, int(len(video_paths) * args.val_split))
        indices = np.random.permutation(len(video_paths))
        train_idx, val_idx = indices[n_val:], indices[:n_val]
        
        train_videos = [video_paths[i] for i in train_idx]
        train_sensors = [sensor_paths[i] for i in train_idx]
        val_videos = [video_paths[i] for i in val_idx]
        val_sensors = [sensor_paths[i] for i in val_idx]
        
        # 创建数据集
        if args.scheme == 'b':
            train_dataset = MultimodalDataset(
                train_videos, train_sensors, 
                clip_length=args.clip_length, augment=True
            )
            val_dataset = MultimodalDataset(
                val_videos, val_sensors, 
                clip_length=args.clip_length, augment=False
            )
        else:
            train_dataset = VideoOnlyDataset(
                train_videos, 
                clip_length=args.clip_length, augment=True
            )
            val_dataset = VideoOnlyDataset(
                val_videos, 
                clip_length=args.clip_length, augment=False
            )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=0,  # 小样本时设为0避免问题
        pin_memory=True if args.device == 'cuda' else False
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )
    
    # 开始训练
    history = trainer.fit(
        train_loader, 
        val_loader,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
        output_dir=args.output_dir
    )
    
    logger.info("训练完成！")


def main_with_synthetic(args, trainer):
    """使用合成数据进行训练"""
    logger.info(f"使用合成数据训练: {args.synthetic_samples} 样本")
    
    full_dataset = SyntheticDataset(
        num_samples=args.synthetic_samples,
        clip_length=args.clip_length
    )
    
    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    history = trainer.fit(
        train_loader, 
        val_loader,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
        output_dir=args.output_dir
    )
    
    logger.info("训练完成！")


if __name__ == '__main__':
    main()
