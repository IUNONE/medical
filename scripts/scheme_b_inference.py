"""
方案B: 多模态融合模型推理

使用方法:
    from scripts.scheme_b_inference import SchemeBPredictor
    
    predictor = SchemeBPredictor(model_path='./outputs/models/scheme_b_best.pth')
    results = predictor.predict(video_path, sensor_path)
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from models.scheme_b import MultimodalRiskPredictor
from scripts.data_preprocessing import VideoPreprocessor
from scripts.utils import RiskConfig, load_sensor_data, load_video

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SchemeBPredictor:
    """
    方案B推理器 - 多模态融合风险预测
    
    支持两种模式:
    1. 完整模式: 视频 + 传感器数据
    2. 仅视频模式: 只使用视频（降级到SimpleVideoOnlyRiskPredictor）
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        clip_length: int = 16,
        stride: int = 8,
        target_size: Tuple[int, int] = (224, 224),
        use_sensor: bool = True
    ):
        """
        初始化预测器
        
        Args:
            model_path: 模型权重路径，None则使用随机初始化
            device: 计算设备
            clip_length: 视频片段长度
            stride: 滑动窗口步长
            target_size: 视频帧目标尺寸
            use_sensor: 是否使用传感器数据
        """
        self.device = device
        self.clip_length = clip_length
        self.stride = stride
        self.target_size = target_size
        self.use_sensor = use_sensor
        self.risk_config = RiskConfig()
        self.preprocessor = VideoPreprocessor(target_size)
        
        # 创建模型
        self.model = MultimodalRiskPredictor(
            video_input_dim=3,
            sensor_input_dim=2,
            fusion_dim=128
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
        sensor_path: Optional[str] = None,
        batch_size: int = 4
    ) -> Dict:
        """
        预测视频的风险
        
        Args:
            video_path: 视频文件路径
            sensor_path: 传感器CSV文件路径（可选）
            batch_size: 批处理大小
            
        Returns:
            包含预测结果的字典:
            {
                'frame': [],           # 帧号
                'time': [],            # 时间（秒）
                'risk_score': [],      # 风险分数 (0-1)
                'risk_level': [],      # 风险等级
                'displacement': [],    # 估计位移 (mm)
                'clip_predictions': [] # 每个clip的预测
            }
        """
        # 加载视频
        frames, fps, width, height = load_video(video_path)
        logger.info(f"加载视频: {len(frames)}帧, {fps}fps")
        
        # 加载传感器数据
        sensor_df = None
        if self.use_sensor and sensor_path:
            try:
                sensor_df, _ = load_sensor_data(sensor_path)
                logger.info(f"加载传感器数据: {len(sensor_df)} 条记录")
            except Exception as e:
                logger.warning(f"加载传感器数据失败: {e}")
        
        # 预处理视频
        processed_frames = self._preprocess_video(frames)
        
        # 创建clips
        clips = self._create_clips(processed_frames)
        logger.info(f"创建 {len(clips)} 个视频片段")
        
        # 预测
        all_predictions = []
        
        with torch.no_grad():
            for i in tqdm(range(0, len(clips), batch_size), desc='Predicting'):
                batch_clips = clips[i:i+batch_size]
                
                # 准备视频输入 [B, C, T, H, W]
                video_batch = torch.stack([torch.from_numpy(c).permute(3, 0, 1, 2) 
                                          for c in batch_clips]).float().to(self.device)
                video_batch = video_batch / 255.0  # 归一化
                
                # 准备传感器输入
                if self.use_sensor and sensor_df is not None:
                    sensor_batch = self._get_sensor_batch(sensor_df, i, len(batch_clips), fps)
                else:
                    # 使用零填充
                    sensor_batch = torch.zeros(len(batch_clips), self.clip_length, 2).to(self.device)
                
                # 预测
                output = self.model(video_batch, sensor_batch)
                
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
        return self._organize_results(all_predictions, len(frames), fps)
        
    def predict_clip(self, video_clip: np.ndarray, sensor_data: Optional[np.ndarray] = None) -> Dict:
        """
        预测单个视频片段
        
        Args:
            video_clip: 视频片段 [T, H, W, C]
            sensor_data: 传感器数据 [T, F]
            
        Returns:
            预测结果字典
        """
        with torch.no_grad():
            # 预处理
            video = torch.from_numpy(video_clip).permute(3, 0, 1, 2).unsqueeze(0).float().to(self.device)
            video = video / 255.0
            
            if sensor_data is not None:
                sensor = torch.from_numpy(sensor_data).unsqueeze(0).float().to(self.device)
            else:
                sensor = torch.zeros(1, self.clip_length, 2).to(self.device)
            
            # 预测
            output = self.model(video, sensor)
            
            risk_score = output['risk_score'].item()
            risk, level, color = self.risk_config.displacement_to_risk(risk_score * 50)
            
            return {
                'risk_score': risk_score,
                'risk_level': level,
                'risk': risk,
                'features': output.get('fused_feat', torch.tensor([])).cpu().numpy()
            }
    
    def _preprocess_video(self, frames: np.ndarray) -> np.ndarray:
        """预处理视频帧"""
        processed = []
        for frame in frames:
            # 调整大小
            import cv2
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
    
    def _get_sensor_batch(
        self, 
        sensor_df: pd.DataFrame, 
        start_idx: int, 
        batch_size: int, 
        fps: float
    ) -> torch.Tensor:
        """获取传感器数据批次"""
        batch_data = []
        
        for i in range(batch_size):
            clip_idx = start_idx + i
            start_frame = clip_idx * self.stride
            
            # 计算时间范围
            start_time = start_frame / fps
            end_time = (start_frame + self.clip_length) / fps
            
            # 提取数据
            if 'time' in sensor_df.columns:
                mask = (sensor_df['time'] >= start_time) & (sensor_df['time'] <= end_time)
                segment = sensor_df[mask]
            else:
                start_s = int(start_time * 50)  # 假设50Hz
                segment = sensor_df.iloc[start_s:start_s + self.clip_length]
            
            # 构建特征
            features = []
            if 'displacement' in segment.columns:
                features.append(segment['displacement'].values)
            else:
                features.append(np.zeros(len(segment)))
                
            if 'force' in segment.columns:
                features.append(segment['force'].values)
            else:
                features.append(np.zeros(len(segment)))
            
            # 转置为 [T, F]
            data = np.array(features).T if len(features) > 0 else np.zeros((self.clip_length, 2))
            
            # 插值到固定长度
            if len(data) < self.clip_length:
                from scipy import interpolate
                x_old = np.linspace(0, 1, len(data)) if len(data) > 1 else [0, 1]
                x_new = np.linspace(0, 1, self.clip_length)
                if len(data) > 1:
                    data = interpolate.interp1d(x_old, data, axis=0, kind='linear', fill_value='edge')(x_new)
                else:
                    data = np.repeat(data, self.clip_length, axis=0)[:self.clip_length]
            else:
                data = data[:self.clip_length]
            
            batch_data.append(data)
        
        return torch.FloatTensor(np.array(batch_data)).to(self.device)
    
    def _organize_results(
        self, 
        predictions: List[Dict], 
        total_frames: int, 
        fps: float
    ) -> Dict:
        """整理预测结果"""
        # 创建完整的帧列表
        frames = list(range(total_frames))
        times = [f / fps for f in frames]
        
        # 初始化结果数组
        risk_scores = [0.0] * total_frames
        risk_levels = ['低风险'] * total_frames
        
        # 填充预测结果
        for pred in predictions:
            frame = pred['frame']
            if 0 <= frame < total_frames:
                risk_scores[frame] = pred['risk_score']
                risk_levels[frame] = pred['risk_level']
        
        # 插值填补未预测的帧
        if len(predictions) > 1:
            pred_frames = [p['frame'] for p in predictions]
            pred_scores = [p['risk_score'] for p in predictions]
            
            for i in range(total_frames):
                if risk_scores[i] == 0.0:
                    # 找到最近的预测点进行插值
                    risk_scores[i] = np.interp(i, pred_frames, pred_scores)
                    risk, level, _ = self.risk_config.displacement_to_risk(risk_scores[i] * 50)
                    risk_levels[i] = level
        
        # 转换为位移（反归一化）
        displacements = [r * 50 for r in risk_scores]  # 假设最大50mm
        
        return {
            'frame': frames,
            'time': times,
            'risk_score': risk_scores,
            'risk_level': risk_levels,
            'displacement': displacements,
            'clip_predictions': predictions
        }


def demo_predict():
    """演示预测"""
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=str, required=True, help='视频路径')
    parser.add_argument('--sensor', type=str, default=None, help='传感器数据路径')
    parser.add_argument('--model', type=str, default='./outputs/models/scheme_b_best.pth', help='模型路径')
    parser.add_argument('--output', type=str, default='./outputs/scheme_b_results.csv', help='输出路径')
    args = parser.parse_args()
    
    # 创建预测器
    predictor = SchemeBPredictor(model_path=args.model if Path(args.model).exists() else None)
    
    # 预测
    results = predictor.predict(args.video, args.sensor)
    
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
