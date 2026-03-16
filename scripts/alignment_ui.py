"""
视频与传感器数据时间对齐UI
"""

import gradio as gr
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from typing import Tuple, Optional
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from scripts.utils import load_video, load_sensor_data, align_video_sensor


def create_alignment_ui():
    """创建时间对齐界面"""
    
    # 全局变量存储数据
    state = {
        'video_frames': None,
        'video_fps': None,
        'sensor_df': None,
        'col_map': None,
        'aligned_df': None
    }
    
    def load_data(video_path: str, sensor_path: str):
        """加载视频和传感器数据"""
        nonlocal state
        
        try:
            # 加载视频
            frames, fps, width, height = load_video(video_path)
            state['video_frames'] = frames
            state['video_fps'] = fps
            
            # 加载传感器数据
            sensor_df, col_map = load_sensor_data(sensor_path)
            state['sensor_df'] = sensor_df
            state['col_map'] = col_map
            
            # 获取第一帧
            first_frame = frames[0]
            
            info = f"""
            ### 数据加载成功
            
            **视频**: {Path(video_path).name}
            - 帧数: {len(frames)}
            - 帧率: {fps:.2f} FPS
            - 分辨率: {width}x{height}
            - 时长: {len(frames)/fps:.2f} 秒
            
            **传感器数据**: {Path(sensor_path).name}
            - 采样数: {len(sensor_df)}
            - 列: {list(sensor_df.columns)}
            """
            
            return first_frame, info, gr.update(visible=True)
            
        except Exception as e:
            return None, f"加载失败: {str(e)}", gr.update(visible=False)
    
    def preview_alignment(time_offset: float, video_start_frame: int):
        """预览对齐效果"""
        nonlocal state
        
        if state['video_frames'] is None or state['sensor_df'] is None:
            return None, "请先加载数据"
        
        try:
            # 对齐
            aligned_df = align_video_sensor(
                state['video_frames'],
                state['video_fps'],
                state['sensor_df'],
                time_offset,
                video_start_frame
            )
            state['aligned_df'] = aligned_df
            
            # 创建预览图
            fig = make_subplots(
                rows=2, cols=1,
                shared_xaxes=True,
                subplot_titles=("视频位移估计（基于光流）", "传感器数据"),
                vertical_spacing=0.1
            )
            
            # 计算视频中的近似位移（基于帧间差分）
            frames = state['video_frames'][video_start_frame:]
            displacements = []
            
            for i in range(1, min(len(frames), 500)):  # 限制预览帧数
                prev = cv2.cvtColor(frames[i-1], cv2.COLOR_RGB2GRAY)
                curr = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)
                
                # 简单的帧间差分作为位移代理
                diff = cv2.absdiff(prev, curr).mean()
                displacements.append(diff)
            
            # 累积位移
            cumsum_disp = np.cumsum(displacements)
            if len(cumsum_disp) > 0:
                cumsum_disp = cumsum_disp / cumsum_disp.max() * 50  # 归一化到0-50mm
            
            time_axis = np.arange(len(cumsum_disp)) / state['video_fps']
            
            fig.add_trace(
                go.Scatter(x=time_axis, y=cumsum_disp, mode='lines', name='视频近似位移'),
                row=1, col=1
            )
            
            # 传感器数据
            sensor_times = aligned_df['video_time'].values[:len(cumsum_disp)]
            
            if 'displacement' in aligned_df.columns:
                sensor_disp = aligned_df['displacement'].values[:len(cumsum_disp)]
                fig.add_trace(
                    go.Scatter(x=sensor_times, y=sensor_disp, mode='lines', name='传感器位移'),
                    row=2, col=1
                )
            
            if 'force' in aligned_df.columns:
                sensor_force = aligned_df['force'].values[:len(cumsum_disp)]
                fig.add_trace(
                    go.Scatter(x=sensor_times, y=sensor_force, mode='lines', name='传感器力值'),
                    row=2, col=1
                )
            
            fig.update_layout(height=600, showlegend=True)
            
            return fig, f"对齐预览完成，偏移: {time_offset:.2f}s, 起始帧: {video_start_frame}"
            
        except Exception as e:
            return None, f"预览失败: {str(e)}"
    
    def save_alignment(output_path: str):
        """保存对齐结果"""
        nonlocal state
        
        if state['aligned_df'] is None:
            return "请先进行对齐预览"
        
        try:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            state['aligned_df'].to_csv(output_path, index=False)
            return f"对齐结果已保存: {output_path}"
        except Exception as e:
            return f"保存失败: {str(e)}"
    
    # 创建界面
    with gr.Blocks(title="视频-传感器时间对齐") as demo:
        gr.Markdown("# 视频与传感器数据时间对齐工具")
        gr.Markdown("调整时间偏移和起始帧，使视频和传感器数据对齐")
        
        with gr.Row():
            with gr.Column(scale=1):
                video_input = gr.Textbox(
                    label="视频文件路径",
                    placeholder="/path/to/video.mp4"
                )
                sensor_input = gr.Textbox(
                    label="传感器CSV文件路径",
                    placeholder="/path/to/sensor.csv"
                )
                load_btn = gr.Button("加载数据", variant="primary")
                
                status = gr.Markdown("请先加载数据")
                
            with gr.Column(scale=2):
                preview_image = gr.Image(label="视频第一帧")
        
        # 对齐参数
        with gr.Row(visible=False) as alignment_params:
            with gr.Column():
                gr.Markdown("### 对齐参数")
                
                time_offset = gr.Slider(
                    label="时间偏移 (秒)",
                    minimum=-10,
                    maximum=10,
                    value=0,
                    step=0.1,
                    info="正数表示视频晚于传感器开始"
                )
                
                video_start_frame = gr.Slider(
                    label="视频起始帧",
                    minimum=0,
                    maximum=10000,
                    value=0,
                    step=1
                )
                
                preview_btn = gr.Button("预览对齐", variant="primary")
                
                output_path = gr.Textbox(
                    label="输出路径",
                    placeholder="./aligned_data.csv"
                )
                save_btn = gr.Button("保存对齐结果")
                
                alignment_status = gr.Markdown("")
        
        # 预览图
        preview_plot = gr.Plot(label="对齐预览")
        
        # 绑定事件
        load_btn.click(
            fn=load_data,
            inputs=[video_input, sensor_input],
            outputs=[preview_image, status, alignment_params]
        )
        
        preview_btn.click(
            fn=preview_alignment,
            inputs=[time_offset, video_start_frame],
            outputs=[preview_plot, alignment_status]
        )
        
        save_btn.click(
            fn=save_alignment,
            inputs=[output_path],
            outputs=[alignment_status]
        )
    
    return demo


def launch_alignment_ui(server_port: int = 7861, share: bool = False):
    """启动对齐UI"""
    demo = create_alignment_ui()
    demo.launch(server_port=server_port, share=share, inbrowser=True)


if __name__ == "__main__":
    launch_alignment_ui()
