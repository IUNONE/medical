"""
数据预处理模块
视频裁剪、标注、数据增强等
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import logging
from tqdm import tqdm

logger = logging.getLogger(__name__)


class VideoPreprocessor:
    """视频预处理器"""
    
    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        self.target_size = target_size
        
    def extract_roi_frames(
        self,
        video_path: str,
        bbox: Tuple[int, int, int, int],
        output_path: Optional[str] = None
    ) -> np.ndarray:
        """
        从视频中提取ROI区域帧
        
        Args:
            video_path: 视频路径
            bbox: (x, y, w, h)
            output_path: 可选的输出视频路径
        """
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        frames = []
        x, y, w, h = bbox
        
        # 如果指定了输出路径，创建视频写入器
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 提取ROI
            roi = frame[y:y+h, x:x+w]
            
            if writer:
                writer.write(roi)
            
            # 转换为RGB并调整大小
            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            roi_resized = cv2.resize(roi_rgb, self.target_size)
            frames.append(roi_resized)
        
        cap.release()
        if writer:
            writer.release()
        
        logger.info(f"提取 {len(frames)} 帧 ROI，尺寸: {self.target_size}")
        return np.array(frames)
    
    def temporal_subsample(
        self,
        frames: np.ndarray,
        target_fps: float = 10.0,
        original_fps: float = 30.0
    ) -> np.ndarray:
        """时间子采样"""
        if target_fps >= original_fps:
            return frames
        
        sample_rate = int(original_fps / target_fps)
        indices = np.arange(0, len(frames), sample_rate)
        
        logger.info(f"时间采样: {len(frames)} -> {len(indices)} 帧")
        return frames[indices]
    
    def normalize_intensity(self, frames: np.ndarray) -> np.ndarray:
        """归一化亮度"""
        # 计算每帧的平均亮度
        means = [f.mean() for f in frames]
        target_mean = np.mean(means)
        
        normalized = []
        for frame in frames:
            frame_mean = frame.mean()
            if frame_mean > 0:
                ratio = target_mean / frame_mean
                normalized_frame = np.clip(frame * ratio, 0, 255).astype(np.uint8)
            else:
                normalized_frame = frame
            normalized.append(normalized_frame)
        
        return np.array(normalized)


class DataAugmentation:
    """数据增强 - 用于小样本场景"""
    
    def __init__(self):
        pass
    
    def spatial_augment(
        self,
        frames: np.ndarray,
        flip_prob: float = 0.5,
        rotate_range: Tuple[float, float] = (-5, 5),
        scale_range: Tuple[float, float] = (0.95, 1.05)
    ) -> np.ndarray:
        """空间增强"""
        h, w = frames[0].shape[:2]
        
        # 随机翻转
        if np.random.rand() < flip_prob:
            frames = np.flip(frames, axis=2)  # 水平翻转
        
        # 随机旋转和缩放
        angle = np.random.uniform(*rotate_range)
        scale = np.random.uniform(*scale_range)
        
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, scale)
        
        augmented = []
        for frame in frames:
            aug_frame = cv2.warpAffine(frame, M, (w, h))
            augmented.append(aug_frame)
        
        return np.array(augmented)
    
    def temporal_augment(
        self,
        frames: np.ndarray,
        speed_range: Tuple[float, float] = (0.9, 1.1)
    ) -> np.ndarray:
        """时间增强 - 改变播放速度"""
        speed = np.random.uniform(*speed_range)
        num_frames = len(frames)
        new_num_frames = int(num_frames / speed)
        
        # 重采样
        indices = np.linspace(0, num_frames - 1, new_num_frames)
        indices = np.clip(indices, 0, num_frames - 1).astype(int)
        
        return frames[indices]
    
    def color_jitter(
        self,
        frames: np.ndarray,
        brightness: float = 0.1,
        contrast: float = 0.1
    ) -> np.ndarray:
        """颜色抖动"""
        jittered = []
        
        for frame in frames:
            # 亮度
            if brightness > 0:
                beta = np.random.uniform(-brightness, brightness) * 255
                frame = np.clip(frame.astype(float) + beta, 0, 255).astype(np.uint8)
            
            # 对比度
            if contrast > 0:
                alpha = 1.0 + np.random.uniform(-contrast, contrast)
                frame = np.clip(frame.astype(float) * alpha, 0, 255).astype(np.uint8)
            
            jittered.append(frame)
        
        return np.array(jittered)
    
    def generate_augmented_clips(
        self,
        frames: np.ndarray,
        num_augmentations: int = 5,
        clip_length: int = 16
    ) -> List[np.ndarray]:
        """
        生成增强后的视频片段
        
        Returns:
            增强后的片段列表
        """
        augmented_clips = []
        
        for _ in range(num_augmentations):
            # 随机选择起始位置
            if len(frames) > clip_length:
                start = np.random.randint(0, len(frames) - clip_length)
                clip = frames[start:start + clip_length].copy()
            else:
                clip = frames.copy()
            
            # 应用增强
            clip = self.spatial_augment(clip)
            clip = self.color_jitter(clip)
            
            augmented_clips.append(clip)
        
        return augmented_clips


class AutoROIExtractor:
    """
    自动ROI提取
    使用运动检测找到橡皮条区域
    """
    
    def __init__(self):
        pass
    
    def detect_motion_roi(
        self,
        video_path: str,
        motion_threshold: float = 0.02,
        min_area_ratio: float = 0.05
    ) -> Tuple[int, int, int, int]:
        """
        基于运动检测自动提取ROI
        
        Returns:
            (x, y, w, h) ROI坐标
        """
        cap = cv2.VideoCapture(video_path)
        
        # 读取前几帧计算运动
        frames = []
        for _ in range(30):  # 前30帧
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        
        cap.release()
        
        if len(frames) < 2:
            raise ValueError("视频帧数不足")
        
        # 计算帧间差分
        height, width = frames[0].shape
        motion_map = np.zeros((height, width), dtype=np.float32)
        
        for i in range(1, len(frames)):
            diff = cv2.absdiff(frames[i], frames[i-1])
            motion_map += diff.astype(np.float32)
        
        motion_map /= len(frames) - 1
        motion_map = cv2.GaussianBlur(motion_map, (21, 21), 0)
        
        # 二值化
        threshold = motion_threshold * 255
        _, binary = cv2.threshold(motion_map, threshold, 255, cv2.THRESH_BINARY)
        binary = binary.astype(np.uint8)
        
        # 形态学操作
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        # 找到最大轮廓
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            # 如果没有找到运动区域，返回中心区域
            w = int(width * 0.3)
            h = int(height * 0.6)
            x = (width - w) // 2
            y = (height - h) // 4
            return (x, y, w, h)
        
        # 选择最大的轮廓
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # 添加边距
        padding = 20
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(width - x, w + 2 * padding)
        h = min(height - y, h + 2 * padding)
        
        logger.info(f"自动检测到ROI: ({x}, {y}, {w}, {h})")
        return (x, y, w, h)


def create_training_data(
    video_paths: List[str],
    sensor_paths: List[str],
    output_dir: str,
    clip_length: int = 16,
    stride: int = 8
) -> pd.DataFrame:
    """
    创建训练数据集
    
    Args:
        video_paths: 视频路径列表
        sensor_paths: 传感器数据路径列表
        output_dir: 输出目录
        clip_length: 片段长度
        stride: 步长
    
    Returns:
        数据信息DataFrame
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    data_records = []
    
    for vid_path, sensor_path in zip(video_paths, sensor_paths):
        logger.info(f"处理视频: {vid_path}")
        
        # 加载数据
        from scripts.utils import load_video, load_sensor_data, align_video_sensor
        frames, fps, width, height = load_video(vid_path)
        sensor_df, col_map = load_sensor_data(sensor_path)
        
        # 对齐
        aligned_df = align_video_sensor(frames, fps, sensor_df)
        
        # 创建视频片段
        preprocessor = VideoPreprocessor()
        
        for start in range(0, len(frames) - clip_length, stride):
            clip = frames[start:start + clip_length]
            
            # 保存片段
            clip_name = f"{Path(vid_path).stem}_clip_{start:06d}.npy"
            clip_path = output_dir / "clips" / clip_name
            clip_path.parent.mkdir(exist_ok=True)
            np.save(clip_path, clip)
            
            # 获取对应的传感器数据
            sensor_clip = aligned_df.iloc[start:start + clip_length]
            
            # 计算平均位移和风险
            if 'displacement' in sensor_clip.columns:
                avg_disp = sensor_clip['displacement'].mean()
            else:
                avg_disp = 0
            
            # 保存记录
            record = {
                'video_name': Path(vid_path).name,
                'clip_path': str(clip_path),
                'start_frame': start,
                'avg_displacement': avg_disp,
                'has_sensor_data': len(sensor_clip) > 0
            }
            data_records.append(record)
    
    # 保存数据信息
    df = pd.DataFrame(data_records)
    df.to_csv(output_dir / "dataset_info.csv", index=False)
    
    logger.info(f"数据集创建完成: {len(df)} 个片段")
    return df


def calibrate_pixel_scale(
    video_path: str,
    known_length_mm: float,
    point1: Tuple[int, int],
    point2: Tuple[int, int]
) -> float:
    """
    标定像素到毫米的转换系数
    
    Args:
        video_path: 视频路径
        known_length_mm: 已知实际长度（毫米）
        point1, point2: 视频中对应两点的像素坐标
    
    Returns:
        像素到毫米的转换系数
    """
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        raise ValueError("无法读取视频")
    
    # 计算像素距离
    p1 = np.array(point1)
    p2 = np.array(point2)
    pixel_distance = np.linalg.norm(p2 - p1)
    
    # 计算转换系数
    scale = known_length_mm / pixel_distance
    
    logger.info(f"标定结果: {scale:.4f} mm/pixel")
    logger.info(f"像素距离: {pixel_distance:.2f} pixels")
    logger.info(f"实际距离: {known_length_mm:.2f} mm")
    
    return scale
