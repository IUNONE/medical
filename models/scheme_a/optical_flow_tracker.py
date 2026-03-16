"""
方案A: 基于光流和特征跟踪的位移估计

由于橡皮条上没有标记点，我们采用以下策略：
1. 使用Shi-Tomasi角点检测在橡皮条ROI内选取跟踪点
2. 使用Lucas-Kanade光流跟踪这些点
3. 计算跟踪点的平均位移作为橡皮条形变估计
4. 将位移映射到风险值
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class TrackingConfig:
    """跟踪配置"""
    max_corners: int = 50
    quality_level: float = 0.01
    min_distance: int = 10
    block_size: int = 7
    win_size: Tuple[int, int] = (15, 15)
    max_level: int = 2
    

class OpticalFlowTracker:
    """
    基于光流的橡皮条形变跟踪器
    """
    
    def __init__(self, config: Optional[TrackingConfig] = None):
        self.config = config or TrackingConfig()
        self.prev_gray = None
        self.tracking_points = None
        self.initial_points = None
        self.point_status = None
        
        # LK光流参数
        self.lk_params = dict(
            winSize=self.config.win_size,
            maxLevel=self.config.max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        # Shi-Tomasi角点检测参数
        self.feature_params = dict(
            maxCorners=self.config.max_corners,
            qualityLevel=self.config.quality_level,
            minDistance=self.config.min_distance,
            blockSize=self.config.block_size
        )
        
    def initialize(self, first_frame: np.ndarray, roi: Optional[Tuple[int, int, int, int]] = None):
        """
        初始化跟踪器
        
        Args:
            first_frame: 第一帧图像 (RGB)
            roi: 橡皮条区域 (x, y, w, h)，如果为None则使用全图
        """
        # 转换为灰度图
        if len(first_frame.shape) == 3:
            gray = cv2.cvtColor(first_frame, cv2.COLOR_RGB2GRAY)
        else:
            gray = first_frame
            
        # 提取ROI
        if roi is not None:
            x, y, w, h = roi
            roi_gray = gray[y:y+h, x:x+w]
            self.roi_offset = (x, y)
        else:
            roi_gray = gray
            self.roi_offset = (0, 0)
            
        self.prev_gray = gray.copy()
        
        # 检测初始角点
        corners = cv2.goodFeaturesToTrack(roi_gray, mask=None, **self.feature_params)
        
        if corners is not None:
            # 将ROI坐标转换为全图坐标
            corners[:, 0, 0] += self.roi_offset[0]
            corners[:, 0, 1] += self.roi_offset[1]
            
            self.tracking_points = corners
            self.initial_points = corners.copy()
            self.point_status = np.ones(len(corners), dtype=bool)
            logger.info(f"初始化跟踪点: {len(corners)} 个")
        else:
            logger.warning("未检测到角点，尝试使用网格点")
            # 使用均匀网格点作为备选
            self.tracking_points = self._create_grid_points(roi_gray.shape[:2], roi)
            self.initial_points = self.tracking_points.copy()
            self.point_status = np.ones(len(self.tracking_points), dtype=bool)
            
    def _create_grid_points(
        self, 
        shape: Tuple[int, int], 
        roi: Optional[Tuple[int, int, int, int]] = None,
        grid_size: int = 5
    ) -> np.ndarray:
        """创建均匀网格点"""
        h, w = shape
        
        if roi is not None:
            x, y, rw, rh = roi
            w, h = rw, rh
            offset_x, offset_y = x, y
        else:
            offset_x, offset_y = 0, 0
            
        # 创建网格
        x_points = np.linspace(offset_x + w*0.2, offset_x + w*0.8, grid_size)
        y_points = np.linspace(offset_y + h*0.2, offset_y + h*0.8, grid_size)
        
        xx, yy = np.meshgrid(x_points, y_points)
        points = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)
        
        return points.reshape(-1, 1, 2)
        
    def track(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        跟踪下一帧
        
        Returns:
            (current_points, displacements, status)
            - current_points: 当前点位置 [N, 1, 2]
            - displacements: 相对于初始位置的位移 [N, 2]
            - status: 跟踪状态 [N]
        """
        if self.prev_gray is None or self.tracking_points is None:
            raise RuntimeError("跟踪器未初始化")
            
        # 转换为灰度图
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        else:
            gray = frame
            
        # 计算光流
        next_points, status, error = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.tracking_points, None, **self.lk_params
        )
        
        if next_points is not None:
            # 筛选有效点
            status = status.flatten().astype(bool)
            
            # 反向检查
            back_points, back_status, _ = cv2.calcOpticalFlowPyrLK(
                gray, self.prev_gray, next_points, None, **self.lk_params
            )
            
            if back_points is not None:
                # 计算前后向误差
                fb_error = np.abs(self.tracking_points - back_points).reshape(-1, 2).max(axis=1)
                status = status & (fb_error < 1.0)  # 误差小于1像素认为有效
            
            # 更新状态
            self.point_status = status
            self.tracking_points = next_points
            self.prev_gray = gray.copy()
            
            # 计算相对于初始位置的位移
            valid_initial = self.initial_points[status].reshape(-1, 2)
            valid_current = next_points[status].reshape(-1, 2)
            displacements = valid_current - valid_initial
            
            return next_points, displacements, status
        else:
            # 跟踪失败
            self.point_status = np.zeros(len(self.tracking_points), dtype=bool)
            return self.tracking_points, np.zeros((0, 2)), self.point_status
    
    def get_mean_displacement(self, displacements: np.ndarray) -> float:
        """
        计算平均位移（沿主要形变方向）
        
        假设橡皮条主要沿垂直方向拉伸，我们取y方向位移
        实际使用时可能需要根据橡皮条方向调整
        """
        if len(displacements) == 0:
            return 0.0
            
        # 使用中位数过滤异常值
        y_displacements = displacements[:, 1]
        median_disp = np.median(y_displacements)
        
        # 只保留与方向一致的位移（假设拉伸方向为正）
        # 这里我们取所有有效点的平均
        mean_disp = np.mean(y_displacements)
        
        return abs(mean_disp)
    
    def visualize(
        self, 
        frame: np.ndarray, 
        points: np.ndarray, 
        displacements: np.ndarray,
        status: np.ndarray,
        risk_info: Optional[Dict] = None
    ) -> np.ndarray:
        """
        可视化跟踪结果
        
        Args:
            risk_info: 包含 'risk', 'level', 'color', 'displacement' 的字典
        """
        vis = frame.copy()
        h, w = vis.shape[:2]
        
        # 绘制初始位置（绿色）
        valid_initial = self.initial_points[status].reshape(-1, 2)
        for pt in valid_initial:
            x, y = pt.astype(int)
            cv2.circle(vis, (x, y), 3, (0, 255, 0), -1)
        
        # 绘制当前位置和轨迹（红色）
        if len(points) > 0:
            valid_current = points[status].reshape(-1, 2)
            for i, (init, curr) in enumerate(zip(valid_initial, valid_current)):
                x1, y1 = init.astype(int)
                x2, y2 = curr.astype(int)
                cv2.line(vis, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.circle(vis, (x2, y2), 3, (0, 0, 255), -1)
        
        # 显示风险信息
        if risk_info is not None:
            # 绘制半透明背景
            overlay = vis.copy()
            cv2.rectangle(overlay, (10, 10), (350, 120), (0, 0, 0), -1)
            vis = cv2.addWeighted(vis, 1, overlay, 0.5, 0)
            
            # 文字信息
            disp_text = f"Displacement: {risk_info['displacement']:.2f} mm"
            risk_text = f"Risk: {risk_info['risk']:.3f}"
            level_text = f"Level: {risk_info['level']}"
            
            # 解析颜色
            color_hex = risk_info['color'].lstrip('#')
            color_rgb = tuple(int(color_hex[i:i+2], 16) for i in (4, 2, 0))
            
            cv2.putText(vis, disp_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (255, 255, 255), 2)
            cv2.putText(vis, risk_text, (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (255, 255, 255), 2)
            cv2.putText(vis, level_text, (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, color_rgb, 2)
        
        return vis


class DenseOpticalFlowEstimator:
    """
    稠密光流位移估计器（备用方案）
    当特征点跟踪不稳定时使用
    """
    
    def __init__(self):
        self.prev_gray = None
        self.initial_mask = None
        
    def initialize(self, first_frame: np.ndarray, roi: Optional[Tuple[int, int, int, int]] = None):
        """初始化"""
        if len(first_frame.shape) == 3:
            gray = cv2.cvtColor(first_frame, cv2.COLOR_RGB2GRAY)
        else:
            gray = first_frame
            
        self.prev_gray = gray.copy()
        
        # 创建ROI掩码
        h, w = gray.shape
        self.initial_mask = np.zeros((h, w), dtype=np.uint8)
        if roi is not None:
            x, y, rw, rh = roi
            self.initial_mask[y:y+rh, x:x+rw] = 255
        else:
            self.initial_mask[:] = 255
            
    def estimate_displacement(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        使用稠密光流估计位移场
        
        Returns:
            (flow_field, mean_magnitude)
        """
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        else:
            gray = frame
            
        # 计算稠密光流 (Farneback)
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2,
            flags=0
        )
        
        self.prev_gray = gray.copy()
        
        # 只计算ROI区域内的光流
        mask = self.initial_mask > 0
        flow_roi = flow[mask]
        
        if len(flow_roi) > 0:
            # 计算平均位移（假设主要沿y方向）
            mean_flow = np.median(flow_roi, axis=0)
            mean_magnitude = abs(mean_flow[1])  # y方向
        else:
            mean_magnitude = 0.0
            
        return flow, mean_magnitude
