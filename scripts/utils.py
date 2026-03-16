"""
通用工具函数模块
"""

import os
import cv2
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class RiskConfig:
    """
    风险配置数据类
    
    根据客户需求定义的风险阈值：
    - 15mm：弹性与塑性的分界点，为中风险起始节点
    - 45mm：材料承载能力峰值点，为高风险起始节点
    - 50mm：材料完全失效临界点
    """
    low_max: float = 15.0        # 低风险上限（中风险起始节点）
    medium_max: float = 35.0     # 中风险上限
    high_max: float = 45.0       # 高风险上限（高风险起始节点）
    critical_threshold: float = 50.0  # 极高风险阈值（材料失效临界点）
    
    def displacement_to_risk(self, displacement: float) -> Tuple[float, str, str]:
        """
        将位移转换为风险值和等级
        
        风险区间映射：
        - 0-15mm (低位移)：风险增长缓慢，线性映射到 0-0.25
        - 15-35mm (中位移)：风险加速增长，非线性映射到 0.25-0.6
        - 35-45mm (高位移)：风险继续增长，映射到 0.6-0.85
        - 45-50mm (临界区)：风险趋于饱和，映射到 0.85-0.99
        - >50mm (失效区)：材料完全失效，风险=1.0
        
        Returns:
            (risk_score, risk_level, risk_color)
        """
        if displacement <= self.low_max:
            # 0-15mm: 低位移区间，风险增长缓慢
            # 线性映射到 0-0.25
            risk = (displacement / self.low_max) * 0.25
            level = "低风险"
            color = "#52c41a"  # 绿色
        elif displacement <= self.medium_max:
            # 15-35mm: 中位移区间，风险加速增长
            # 使用非线性映射体现加速特性 (幂次1.5)
            ratio = (displacement - self.low_max) / (self.medium_max - self.low_max)
            risk = 0.25 + (ratio ** 1.5) * 0.35
            level = "中风险"
            color = "#faad14"  # 黄色
        elif displacement <= self.high_max:
            # 35-45mm: 高位移区间前半段，风险继续增长
            # 45mm是材料承载能力峰值点（高风险起始节点）
            ratio = (displacement - self.medium_max) / (self.high_max - self.medium_max)
            risk = 0.6 + ratio * 0.25
            level = "高风险"
            color = "#fa8c16"  # 橙色
        elif displacement <= self.critical_threshold:
            # 45-50mm: 临界区，材料接近失效
            # 风险增长趋于饱和
            ratio = (displacement - self.high_max) / (self.critical_threshold - self.high_max)
            risk = 0.85 + ratio * 0.14
            level = "极高风险"
            color = "#f5222d"  # 红色
        else:
            # >50mm: 材料完全失效
            risk = 1.0
            level = "材料失效"
            color = "#820014"  # 深红/黑色
            
        return risk, level, color


def load_config(config_path: str = "./configs/config.yaml") -> Dict:
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_video(video_path: str) -> Tuple[np.ndarray, float, int, int]:
    """
    加载视频文件
    
    Returns:
        (frames, fps, width, height)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    cap.release()
    
    logger.info(f"加载视频: {Path(video_path).name}, "
                f"帧数: {len(frames)}, FPS: {fps}, 尺寸: {width}x{height}")
    
    return np.array(frames), fps, width, height


def load_sensor_data(csv_path: str) -> pd.DataFrame:
    """加载应力应变传感器数据"""
    df = pd.read_csv(csv_path)
    
    # 尝试自动识别列
    # 常见的列名变体
    displacement_cols = ['displacement', '位移', 'extension', 'length', 'mm', 'position']
    force_cols = ['force', '力', 'stress', 'load', 'n', 'newton']
    time_cols = ['time', '时间', 'timestamp', 't', '秒']
    
    # 标准化列名（小写匹配）
    df.columns = [c.strip() for c in df.columns]
    col_map = {}
    
    for col in df.columns:
        col_lower = col.lower()
        for dcol in displacement_cols:
            if dcol in col_lower:
                col_map['displacement'] = col
                break
        for fcol in force_cols:
            if fcol in col_lower:
                col_map['force'] = col
                break
        for tcol in time_cols:
            if tcol in col_lower:
                col_map['time'] = col
                break
    
    logger.info(f"传感器数据列映射: {col_map}")
    return df, col_map


def align_video_sensor(
    video_frames: np.ndarray,
    video_fps: float,
    sensor_df: pd.DataFrame,
    time_offset: float = 0.0,
    video_start_frame: int = 0
) -> pd.DataFrame:
    """
    对齐视频和传感器数据
    
    Args:
        video_frames: 视频帧数组
        video_fps: 视频帧率
        sensor_df: 传感器数据DataFrame
        time_offset: 时间偏移（秒），正数表示视频晚于传感器开始
        video_start_frame: 视频起始帧
    
    Returns:
        对齐后的DataFrame，包含每帧对应的传感器数据
    """
    num_frames = len(video_frames)
    video_duration = num_frames / video_fps
    
    # 生成视频时间轴
    video_times = np.arange(video_start_frame, num_frames) / video_fps + time_offset
    
    # 获取传感器时间
    if 'time' in sensor_df.columns:
        sensor_times = sensor_df['time'].values
    else:
        # 假设从0开始，按采样率生成
        sample_rate = 50  # Hz
        sensor_times = np.arange(len(sensor_df)) / sample_rate
    
    # 插值对齐
    aligned_data = {}
    for col in sensor_df.columns:
        if col == 'time':
            continue
        aligned_data[col] = np.interp(
            video_times, 
            sensor_times, 
            sensor_df[col].values,
            left=np.nan,
            right=np.nan
        )
    
    aligned_df = pd.DataFrame(aligned_data)
    aligned_df['video_frame'] = np.arange(video_start_frame, num_frames)
    aligned_df['video_time'] = video_times - time_offset
    
    return aligned_df


def temporal_smooth(data: np.ndarray, window_size: int = 5) -> np.ndarray:
    """时序平滑"""
    if len(data) < window_size:
        return data
    kernel = np.ones(window_size) / window_size
    return np.convolve(data, kernel, mode='same')


def resize_frames(frames: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """调整帧尺寸"""
    resized = []
    for frame in frames:
        resized.append(cv2.resize(frame, target_size))
    return np.array(resized)


def extract_roi(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    """
    提取ROI区域
    
    Args:
        bbox: (x, y, w, h)
    """
    x, y, w, h = bbox
    return frame[y:y+h, x:x+w]


def save_results(
    output_dir: str,
    video_name: str,
    predictions: Dict,
    scheme_name: str
):
    """保存预测结果"""
    output_path = Path(output_dir) / scheme_name
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 保存为CSV
    df = pd.DataFrame(predictions)
    csv_path = output_path / f"{video_name}_predictions.csv"
    df.to_csv(csv_path, index=False)
    
    logger.info(f"结果已保存: {csv_path}")
    return csv_path
