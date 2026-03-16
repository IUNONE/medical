"""
方案C: 端到端视频风险预测推理

使用方法:
    from scripts.scheme_c_inference import SchemeCPredictor
    
    predictor = SchemeCPredictor(model_path='./outputs/models/scheme_c_best.pth')
    results = predictor.predict(video_path)
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from models.scheme_c import EndToEndRiskPredictor
from scripts.utils import RiskConfig, load_video

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SchemeCPredictor:
    """
    方案C推理器 - 端到端视频风险预测
    
    特点:
    - 纯视频输入，无需传感器数据
    - 使用Transformer提取时空特征
    - 直接输出风险分数
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        clip_length: int = 16,
        stride: int = 8,
        target_size: Tuple[int, int] = (224, 224),
        img_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 192,
        depth: int = 6
    ):
        """
        初始化预测器
        
        Args:
            model_path: 模型权重路径，None则使用随机初始化
            device: 计算设备
            clip_length: 视频片段长度
            stride: 滑动窗口步长
            target_size: 视频帧目标尺寸
        """
        self.device = device
        self.clip_length = clip_length
        self.stride = stride
        self.target_size = target_size
        self.risk_config = RiskConfig()
        
        # 创建模型
        self.model = EndToEndRiskPredictor(
            img_size=img_size,
            patch_size=patch_size,
            tubelet_size=2,
            embed_dim=embed_dim,
            depth=depth,
            num_frames=clip_length
        ).to(device)
        
        # 加载权重
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
            logger.info(f"加载模型: {model_path}")
        else:
            logger.warning(f"未找到模型权重，使用随机初始化: {model_path}")
            
        self.model.eval()
        
    def load_model(self, model_path: str):
        """加载模型权重"""
        checkpoint = torch.load(model_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        logger.info(f"模型加载成功: {model_path}")
        
    def save_model(self, model_path: str):
        """保存模型权重"""
        torch.save(self.model.state_dict(), model_path)
        logger.info(f"模型保存至: {model_path}")
        
    def predict(
        self,
        video_path: str,
        batch_size: int = 4,
        aggregate_clips: bool = True
    ) -> Dict:
        """
        预测视频的风险
        
        Args:
            video_path: 视频文件路径
            batch_size: 批处理大小
            aggregate_clips: 是否聚合多个clip的预测结果
            
        Returns:
            包含预测结果的字典
        """
        # 加载视频
        frames, fps, width, height = load_video(video_path)
        logger.info(f"加载视频: {len(frames)}帧, {fps}fps")
        
        # 预处理视频
        processed_frames = self._preprocess_video(frames)
        
        # 创建clips
        clips = self._create_clips(processed_frames)
        logger.info(f"创建 {len(clips)} 个视频片段")
        
        if len(clips) == 0:
            logger.warning("视频太短，无法创建有效的视频片段")
            return self._empty_results(len(frames), fps)
        
        # 预测
        all_predictions = []
        
        with torch.no_grad():
            for i in tqdm(range(0, len(clips), batch_size), desc='Predicting'):
                batch_clips = clips[i:i+batch_size]
                
                # 准备输入 [B, C, T, H, W]
                video_batch = torch.stack([torch.from_numpy(c).permute(3, 0, 1, 2) 
                                          for c in batch_clips]).float().to(self.device)
                video_batch = video_batch / 255.0
                
                # 标准化 (ImageNet)
                mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1).to(self.device)
                std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1).to(self.device)
                video_batch = (video_batch - mean) / std
                
                # 预测
                output = self.model(video_batch)
                
                # 收集结果
                for j, risk_score in enumerate(output['risk_score'].cpu().numpy()):
                    clip_idx = i + j
                    frame_idx = clip_idx * self.stride + self.clip_length // 2
                    
                    risk, level, color = self.risk_config.displacement_to_risk(risk_score * 50)
                    
                    all_predictions.append({
                        'frame': int(frame_idx),
                        'time': frame_idx / fps,
                        'risk_score': float(risk_score),
                        'risk_level': level,
                        'clip_idx': clip_idx
                    })
        
        # 整理结果
        return self._organize_results(all_predictions, len(frames), fps, aggregate_clips)
        
    def predict_clip(self, video_clip: np.ndarray) -> Dict:
        """
        预测单个视频片段
        
        Args:
            video_clip: 视频片段 [T, H, W, C] 或 [B, T, H, W, C]
            
        Returns:
            预测结果字典
        """
        with torch.no_grad():
            # 处理输入
            if video_clip.ndim == 4:  # [T, H, W, C]
                video = torch.from_numpy(video_clip).permute(3, 0, 1, 2).unsqueeze(0).float()
            else:  # [B, T, H, W, C]
                video = torch.from_numpy(video_clip).permute(0, 4, 1, 2, 3).float()
            
            video = video.to(self.device) / 255.0
            
            # 标准化
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1).to(self.device)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1).to(self.device)
            video = (video - mean) / std
            
            # 预测
            output = self.model(video)
            
            if video_clip.ndim == 4:  # 单样本
                risk_score = output['risk_score'].item()
                risk, level, color = self.risk_config.displacement_to_risk(risk_score * 50)
                
                return {
                    'risk_score': risk_score,
                    'risk_level': level,
                    'risk': risk,
                    'features': output.get('features', torch.tensor([])).cpu().numpy()
                }
            else:  # 多样本
                results = []
                for i, risk_score in enumerate(output['risk_score'].cpu().numpy()):
                    risk, level, color = self.risk_config.displacement_to_risk(risk_score * 50)
                    results.append({
                        'risk_score': risk_score,
                        'risk_level': level,
                        'risk': risk
                    })
                return results
    
    def predict_with_temporal_aggregation(self, video_path: str, overlap: float = 0.5) -> Dict:
        """
        使用时序聚合进行预测（更平滑的结果）
        
        Args:
            video_path: 视频文件路径
            overlap: 片段重叠比例
            
        Returns:
            预测结果
        """
        # 加载视频
        frames, fps, _, _ = load_video(video_path)
        
        # 计算步长（带重叠）
        stride = int(self.clip_length * (1 - overlap))
        
        # 预处理
        processed_frames = self._preprocess_video(frames)
        
        # 创建重叠的clips
        clips = []
        clip_centers = []
        
        for start in range(0, len(processed_frames) - self.clip_length + 1, stride):
            clip = processed_frames[start:start + self.clip_length]
            if len(clip) == self.clip_length:
                clips.append(clip)
                clip_centers.append(start + self.clip_length // 2)
        
        if len(clips) == 0:
            return self._empty_results(len(frames), fps)
        
        # 批量预测
        all_scores = []
        
        with torch.no_grad():
            for i in range(0, len(clips), 4):  # batch_size=4
                batch_clips = clips[i:min(i+4, len(clips))]
                
                video_batch = torch.stack([torch.from_numpy(c).permute(3, 0, 1, 2) 
                                          for c in batch_clips]).float().to(self.device)
                video_batch = video_batch / 255.0
                
                # 标准化
                mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1).to(self.device)
                std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1).to(self.device)
                video_batch = (video_batch - mean) / std
                
                output = self.model(video_batch)
                all_scores.extend(output['risk_score'].cpu().numpy().tolist())
        
        # 将clip预测映射到帧
        frame_scores = [[] for _ in range(len(frames))]
        
        for center, score in zip(clip_centers, all_scores):
            # 这个clip影响中心帧附近的帧
            influence_range = self.clip_length // 2
            for offset in range(-influence_range, influence_range + 1):
                frame_idx = center + offset
                if 0 <= frame_idx < len(frames):
                    weight = 1.0 - abs(offset) / (influence_range + 1)  # 距离越远权重越小
                    frame_scores[frame_idx].append((score, weight))
        
        # 加权平均
        final_scores = []
        final_levels = []
        
        for scores in frame_scores:
            if len(scores) > 0:
                total_weight = sum(w for _, w in scores)
                weighted_score = sum(s * w for s, w in scores) / total_weight
            else:
                weighted_score = 0.0
            
            final_scores.append(weighted_score)
            risk, level, _ = self.risk_config.displacement_to_risk(weighted_score * 50)
            final_levels.append(level)
        
        times = [f / fps for f in range(len(frames))]
        displacements = [s * 50 for s in final_scores]
        
        return {
            'frame': list(range(len(frames))),
            'time': times,
            'risk_score': final_scores,
            'risk_level': final_levels,
            'displacement': displacements
        }
    
    def _preprocess_video(self, frames: np.ndarray) -> np.ndarray:
        """预处理视频帧"""
        import cv2
        processed = []
        for frame in frames:
            frame_resized = cv2.resize(frame, self.target_size)
            processed.append(frame_resized)
        return np.array(processed)
    
    def _create_clips(self, frames: np.ndarray) -> List[np.ndarray]:
        """创建视频片段"""
        clips = []
        for start in range(0, len(frames) - self.clip_length + 1, self.stride):
            clip = frames[start:start + self.clip_length]
            if len(clip) == self.clip_length:
                clips.append(clip)
        return clips
    
    def _organize_results(
        self, 
        predictions: List[Dict], 
        total_frames: int, 
        fps: float,
        aggregate: bool = True
    ) -> Dict:
        """整理预测结果"""
        frames = list(range(total_frames))
        times = [f / fps for f in frames]
        
        # 初始化
        risk_scores = [0.0] * total_frames
        risk_levels = ['低风险'] * total_frames
        
        if aggregate and len(predictions) > 0:
            # 每个帧可能被多个clip覆盖，进行聚合
            frame_votes = [[] for _ in range(total_frames)]
            
            for pred in predictions:
                center_frame = pred['frame']
                # 这个clip覆盖的帧范围
                start_frame = max(0, center_frame - self.clip_length // 2)
                end_frame = min(total_frames, center_frame + self.clip_length // 2)
                
                for f in range(start_frame, end_frame):
                    frame_votes[f].append(pred['risk_score'])
            
            # 聚合（取平均）
            for i in range(total_frames):
                if len(frame_votes[i]) > 0:
                    risk_scores[i] = np.mean(frame_votes[i])
                    risk, level, _ = self.risk_config.displacement_to_risk(risk_scores[i] * 50)
                    risk_levels[i] = level
        else:
            # 直接填充
            for pred in predictions:
                frame = pred['frame']
                if 0 <= frame < total_frames:
                    risk_scores[frame] = pred['risk_score']
                    risk_levels[frame] = pred['risk_level']
        
        # 插值填补空缺
        if len(predictions) > 1:
            pred_frames = [p['frame'] for p in predictions]
            pred_scores = [p['risk_score'] for p in predictions]
            
            for i in range(total_frames):
                if risk_scores[i] == 0.0:
                    risk_scores[i] = np.interp(i, pred_frames, pred_scores)
                    risk, level, _ = self.risk_config.displacement_to_risk(risk_scores[i] * 50)
                    risk_levels[i] = level
        
        displacements = [r * 50 for r in risk_scores]
        
        return {
            'frame': frames,
            'time': times,
            'risk_score': risk_scores,
            'risk_level': risk_levels,
            'displacement': displacements,
            'clip_predictions': predictions
        }
    
    def _empty_results(self, total_frames: int, fps: float) -> Dict:
        """返回空结果"""
        frames = list(range(total_frames))
        return {
            'frame': frames,
            'time': [f / fps for f in frames],
            'risk_score': [0.0] * total_frames,
            'risk_level': ['低风险'] * total_frames,
            'displacement': [0.0] * total_frames,
            'clip_predictions': []
        }


def demo_predict():
    """演示预测"""
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=str, required=True, help='视频路径')
    parser.add_argument('--model', type=str, default='./outputs/models/scheme_c_best.pth', help='模型路径')
    parser.add_argument('--output', type=str, default='./outputs/scheme_c_results.csv', help='输出路径')
    parser.add_argument('--temporal_agg', action='store_true', help='使用时序聚合')
    args = parser.parse_args()
    
    # 创建预测器
    predictor = SchemeCPredictor(model_path=args.model if Path(args.model).exists() else None)
    
    # 预测
    if args.temporal_agg:
        results = predictor.predict_with_temporal_aggregation(args.video)
    else:
        results = predictor.predict(args.video)
    
    # 保存结果
    df = pd.DataFrame({
        'frame': results['frame'],
        'time': results['time'],
        'displacement': results['displacement'],
        'risk_score': results['risk_score'],
        'risk_level': results['risk_level']
    })
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    
    logger.info(f"结果已保存: {output_path}")
    logger.info(f"平均风险: {np.mean(results['risk_score']):.3f}")
    logger.info(f"最高风险等级: {max(set(results['risk_level']), key=results['risk_level'].count)}")


if __name__ == '__main__':
    demo_predict()
