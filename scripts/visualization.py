"""
可视化模块
提供风险曲线、视频同步播放等功能
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import cv2
import logging

logger = logging.getLogger(__name__)


def create_risk_curve_plot(
    time_axis: np.ndarray,
    displacement: np.ndarray,
    risk_score: np.ndarray,
    risk_level: List[str],
    sensor_data: Optional[np.ndarray] = None,
    title: str = "风险预测曲线"
) -> go.Figure:
    """
    创建风险曲线图
    
    Args:
        time_axis: 时间轴（秒）
        displacement: 位移数组 (mm)
        risk_score: 风险分数数组 (0-1)
        risk_level: 风险等级列表
        sensor_data: 传感器数据（如力值）
    """
    # 创建子图
    fig = make_subplots(
        rows=3 if sensor_data is not None else 2,
        cols=1,
        shared_xaxes=True,
        subplot_titles=("位移曲线", "风险分数", "传感器力值") if sensor_data is not None else ("位移曲线", "风险分数"),
        vertical_spacing=0.08
    )
    
    # 颜色映射
    colors = {
        '低风险': '#52c41a',
        '中风险': '#faad14',
        '高风险': '#fa8c16',
        '极高风险': '#f5222d',
        '材料失效': '#820014'
    }
    
    # 1. 位移曲线
    fig.add_trace(
        go.Scatter(
            x=time_axis,
            y=displacement,
            mode='lines',
            name='位移 (mm)',
            line=dict(color='#1890ff', width=2),
            hovertemplate='时间: %{x:.2f}s<br>位移: %{y:.2f}mm<extra></extra>'
        ),
        row=1, col=1
    )
    
    # 添加阈值线
    thresholds = [
        (15, '中风险阈值', '#faad14'),
        (35, '高风险阈值', '#fa8c16'),
        (45, '极高风险阈值', '#f5222d'),
        (50, '材料失效阈值', '#820014')
    ]
    
    for val, name, color in thresholds:
        fig.add_hline(
            y=val, 
            line_dash="dash", 
            line_color=color,
            annotation_text=name,
            annotation_position="right",
            row=1, col=1
        )
    
    # 2. 风险分数曲线
    fig.add_trace(
        go.Scatter(
            x=time_axis,
            y=risk_score,
            mode='lines',
            name='风险分数',
            line=dict(color='#722ed1', width=2),
            fill='tozeroy',
            fillcolor='rgba(114, 46, 209, 0.1)',
            hovertemplate='时间: %{x:.2f}s<br>风险: %{y:.3f}<extra></extra>'
        ),
        row=2, col=1
    )
    
    # 添加风险等级区域背景色
    level_changes = []
    current_level = risk_level[0] if len(risk_level) > 0 else '低风险'
    change_start = 0
    
    for i, level in enumerate(risk_level):
        if level != current_level:
            level_changes.append({
                'level': current_level,
                'start': time_axis[change_start],
                'end': time_axis[i],
                'color': colors.get(current_level, '#999')
            })
            current_level = level
            change_start = i
    
    # 添加最后一个区间
    if len(time_axis) > 0:
        level_changes.append({
            'level': current_level,
            'start': time_axis[change_start],
            'end': time_axis[-1],
            'color': colors.get(current_level, '#999')
        })
    
    for change in level_changes:
        fig.add_vrect(
            x0=change['start'],
            x1=change['end'],
            fillcolor=change['color'],
            opacity=0.1,
            layer="below",
            line_width=0,
            row=2, col=1
        )
    
    # 3. 传感器数据（如果有）
    if sensor_data is not None:
        fig.add_trace(
            go.Scatter(
                x=time_axis,
                y=sensor_data,
                mode='lines',
                name='力值 (N)',
                line=dict(color='#13c2c2', width=2),
                hovertemplate='时间: %{x:.2f}s<br>力值: %{y:.2f}N<extra></extra>'
            ),
            row=3, col=1
        )
    
    # 更新布局
    fig.update_layout(
        title=dict(text=title, font=dict(size=20)),
        hovermode='x unified',
        showlegend=True,
        height=700 if sensor_data is not None else 600,
        template='plotly_white'
    )
    
    # 更新y轴标签
    fig.update_yaxes(title_text="位移 (mm)", row=1, col=1)
    fig.update_yaxes(title_text="风险分数", range=[0, 1], row=2, col=1)
    if sensor_data is not None:
        fig.update_yaxes(title_text="力值 (N)", row=3, col=1)
    
    fig.update_xaxes(title_text="时间 (s)", row=3 if sensor_data is not None else 2, col=1)
    
    return fig


def create_comparison_plot(
    time_axis: np.ndarray,
    schemes_results: Dict[str, Dict],
    ground_truth: Optional[np.ndarray] = None
) -> go.Figure:
    """
    对比三个方案的风险预测结果
    
    Args:
        schemes_results: {
            '方案A-光流跟踪': {'risk': [...], 'displacement': [...]},
            '方案B-多模态融合': {'risk': [...]},
            '方案C-端到端': {'risk': [...]}
        }
    """
    fig = go.Figure()
    
    colors = {
        '方案A-光流跟踪': '#1890ff',
        '方案B-多模态融合': '#52c41a',
        '方案C-端到端': '#722ed1'
    }
    
    # 绘制各方案风险曲线
    for scheme_name, results in schemes_results.items():
        risk = results.get('risk', [])
        if len(risk) > 0:
            fig.add_trace(go.Scatter(
                x=time_axis[:len(risk)],
                y=risk,
                mode='lines',
                name=f'{scheme_name}',
                line=dict(color=colors.get(scheme_name, '#999'), width=2)
            ))
    
    # 绘制真实值（如果有）
    if ground_truth is not None:
        fig.add_trace(go.Scatter(
            x=time_axis[:len(ground_truth)],
            y=ground_truth,
            mode='lines',
            name='真实风险',
            line=dict(color='#f5222d', width=3, dash='dash')
        ))
    
    # 添加风险阈值线
    for val, name in [(0.25, '中风险'), (0.6, '高风险'), (0.85, '极高风险')]:
        fig.add_hline(
            y=val,
            line_dash="dot",
            line_color="#999",
            annotation_text=name,
            annotation_position="right"
        )
    
    fig.update_layout(
        title="多方案风险预测对比",
        xaxis_title="时间 (s)",
        yaxis_title="风险分数",
        yaxis_range=[0, 1],
        hovermode='x unified',
        height=500,
        template='plotly_white'
    )
    
    return fig


def create_displacement_validation_plot(
    time_axis: np.ndarray,
    predicted_disp: np.ndarray,
    sensor_disp: Optional[np.ndarray] = None
) -> go.Figure:
    """
    位移估计验证图 - 对比视频估计和传感器测量
    """
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        subplot_titles=("位移对比", "误差分析"),
        vertical_spacing=0.1
    )
    
    # 预测位移
    fig.add_trace(
        go.Scatter(
            x=time_axis,
            y=predicted_disp,
            mode='lines',
            name='视频估计位移',
            line=dict(color='#1890ff', width=2)
        ),
        row=1, col=1
    )
    
    # 传感器位移
    if sensor_disp is not None:
        fig.add_trace(
            go.Scatter(
                x=time_axis[:len(sensor_disp)],
                y=sensor_disp,
                mode='lines',
                name='传感器测量位移',
                line=dict(color='#52c41a', width=2)
            ),
            row=1, col=1
        )
        
        # 误差
        min_len = min(len(predicted_disp), len(sensor_disp))
        error = predicted_disp[:min_len] - sensor_disp[:min_len]
        
        fig.add_trace(
            go.Scatter(
                x=time_axis[:min_len],
                y=error,
                mode='lines',
                name='误差',
                line=dict(color='#f5222d', width=1.5),
                fill='tozeroy',
                fillcolor='rgba(245, 34, 45, 0.1)'
            ),
            row=2, col=1
        )
        
        # 统计信息
        mae = np.mean(np.abs(error))
        rmse = np.sqrt(np.mean(error ** 2))
        
        fig.add_annotation(
            xref="paper", yref="paper",
            x=0.99, y=0.35,
            text=f"MAE: {mae:.2f}mm<br>RMSE: {rmse:.2f}mm",
            showarrow=False,
            font=dict(size=12),
            bgcolor="rgba(255, 255, 255, 0.8)",
            bordercolor="#999",
            borderwidth=1
        )
    
    fig.update_layout(
        title="位移估计验证",
        height=600,
        template='plotly_white',
        showlegend=True
    )
    
    fig.update_yaxes(title_text="位移 (mm)", row=1, col=1)
    fig.update_yaxes(title_text="误差 (mm)", row=2, col=1)
    fig.update_xaxes(title_text="时间 (s)", row=2, col=1)
    
    return fig


def save_plot(fig: go.Figure, output_path: str, formats: List[str] = ['html', 'png']):
    """保存图表"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    for fmt in formats:
        if fmt == 'html':
            fig.write_html(str(output_path.with_suffix('.html')))
        elif fmt == 'png':
            fig.write_image(str(output_path.with_suffix('.png')), scale=2)
        elif fmt == 'pdf':
            fig.write_image(str(output_path.with_suffix('.pdf')))
    
    logger.info(f"图表已保存: {output_path}")


class VideoRiskVisualizer:
    """
    视频和风险曲线同步可视化
    """
    
    def __init__(
        self,
        video_path: str,
        predictions: Dict,
        output_path: Optional[str] = None
    ):
        self.video_path = video_path
        self.predictions = predictions
        self.output_path = output_path
        
        # 加载视频信息
        cap = cv2.VideoCapture(video_path)
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        
    def create_annotated_video(self, show_tracking: bool = True) -> str:
        """
        创建带风险标注的视频
        
        Args:
            show_tracking: 是否显示跟踪点
        """
        if self.output_path is None:
            self.output_path = str(Path(self.video_path).with_suffix('.annotated.mp4'))
        
        cap = cv2.VideoCapture(self.video_path)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(
            self.output_path, 
            fourcc, 
            self.fps, 
            (self.width, self.height)
        )
        
        frame_idx = 0
        risk_scores = self.predictions.get('risk_score', [])
        risk_levels = self.predictions.get('risk_level', [])
        displacements = self.predictions.get('displacement', [])
        
        # 颜色映射
        level_colors = {
            '低风险': (82, 196, 26),      # BGR
            '中风险': (20, 173, 250),
            '高风险': (22, 140, 250),
            '极高风险': (45, 34, 245),
            '材料失效': (20, 0, 130)
        }
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 添加风险信息覆盖
            if frame_idx < len(risk_scores):
                risk = risk_scores[frame_idx]
                level = risk_levels[frame_idx] if frame_idx < len(risk_levels) else '未知'
                disp = displacements[frame_idx] if frame_idx < len(displacements) else 0
                
                color = level_colors.get(level, (128, 128, 128))
                
                # 背景
                overlay = frame.copy()
                cv2.rectangle(overlay, (10, 10), (400, 140), (0, 0, 0), -1)
                cv2.addWeighted(frame, 1, overlay, 0.6, 0, frame)
                
                # 文字
                cv2.putText(frame, f"Risk Score: {risk:.3f}", (20, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                cv2.putText(frame, f"Level: {level}", (20, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                cv2.putText(frame, f"Displacement: {disp:.1f} mm", (20, 130),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # 进度条
                bar_width = 300
                bar_height = 20
                bar_x = self.width - bar_width - 20
                bar_y = 30
                
                # 背景条
                cv2.rectangle(frame, (bar_x, bar_y), 
                             (bar_x + bar_width, bar_y + bar_height),
                             (50, 50, 50), -1)
                
                # 风险条
                risk_width = int(bar_width * risk)
                cv2.rectangle(frame, (bar_x, bar_y),
                             (bar_x + risk_width, bar_y + bar_height),
                             color, -1)
            
            out.write(frame)
            frame_idx += 1
        
        cap.release()
        out.release()
        
        logger.info(f"标注视频已保存: {self.output_path}")
        return self.output_path
