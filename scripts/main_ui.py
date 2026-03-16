"""
主UI - 手术视频风险预测模型
整合三个方案的可视化界面
"""

import gradio as gr
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import plotly.graph_objects as go
import torch

from scripts.utils import (
    load_config, load_video, RiskConfig, 
    save_results, temporal_smooth
)
from scripts.visualization import (
    create_risk_curve_plot,
    create_comparison_plot,
    create_displacement_validation_plot,
    VideoRiskVisualizer
)
from models.scheme_a.optical_flow_tracker import (
    OpticalFlowTracker, DenseOpticalFlowEstimator
)
from scripts.scheme_b_inference import SchemeBPredictor
from scripts.scheme_c_inference import SchemeCPredictor
import torch
from models.scheme_a import TrackingConfig


class RiskPredictorApp:
    """风险预测应用"""
    
    def __init__(self):
        self.config = load_config()
        self.risk_config = RiskConfig(
            low_max=self.config['risk_thresholds']['low_risk_max'],
            medium_max=self.config['risk_thresholds']['medium_risk_max'],
            high_max=self.config['risk_thresholds']['high_risk_max'],
            critical_threshold=self.config['risk_thresholds']['critical_threshold']
        )
        
        # 模型实例
        self.scheme_a_model = None
        self.scheme_b_model = None
        self.scheme_c_model = None
        
        # 当前数据
        self.current_video_path = None
        self.current_frames = None
        self.current_fps = None
        self.current_predictions = {}
        
        # 设备
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"使用设备: {self.device}")
        
    def run_scheme_a(
        self,
        video_path: str,
        roi_x: int = 50,
        roi_y: int = 50,
        roi_w: int = 100,
        roi_h: int = 200,
        pixel_to_mm: float = 0.5,
        use_dense_flow: bool = False,
        smooth_window: int = 5
    ) -> Tuple[pd.DataFrame, go.Figure, go.Figure, str]:
        """
        运行方案A: 光流跟踪
        
        Args:
            video_path: 视频路径
            roi_x, roi_y, roi_w, roi_h: ROI区域
            pixel_to_mm: 像素到毫米的转换系数
            use_dense_flow: 是否使用稠密光流
            smooth_window: 平滑窗口大小
        """
        try:
            # 加载视频
            frames, fps, width, height = load_video(video_path)
            self.current_frames = frames
            self.current_fps = fps
            
            # 初始化跟踪器
            if use_dense_flow:
                tracker = DenseOpticalFlowEstimator()
            else:
                tracker = OpticalFlowTracker()
            
            # 设置ROI
            roi = (roi_x, roi_y, roi_w, roi_h)
            tracker.initialize(frames[0], roi)
            
            # 逐帧跟踪
            displacements = []
            risk_scores = []
            risk_levels = []
            
            print(f"开始处理 {len(frames)} 帧...")
            
            for i, frame in enumerate(frames[1:], 1):
                if i % 100 == 0:
                    print(f"处理第 {i}/{len(frames)} 帧")
                
                if use_dense_flow:
                    _, disp = tracker.estimate_displacement(frame)
                else:
                    points, disp_vectors, status = tracker.track(frame)
                    disp = tracker.get_mean_displacement(disp_vectors)
                
                # 转换为实际位移
                real_disp = disp * pixel_to_mm
                displacements.append(real_disp)
                
                # 计算风险
                risk, level, color = self.risk_config.displacement_to_risk(real_disp)
                risk_scores.append(risk)
                risk_levels.append(level)
            
            # 添加首帧（位移为0）
            displacements = [0] + displacements
            risk_scores = [0] + risk_scores
            risk_levels = ['低风险'] + risk_levels
            
            # 平滑
            if smooth_window > 1:
                displacements = temporal_smooth(np.array(displacements), smooth_window).tolist()
                risk_scores = temporal_smooth(np.array(risk_scores), smooth_window).tolist()
            
            # 创建时间轴
            time_axis = np.arange(len(displacements)) / fps
            
            # 保存结果
            predictions = {
                'frame': list(range(len(displacements))),
                'time': time_axis,
                'displacement': displacements,
                'risk_score': risk_scores,
                'risk_level': risk_levels
            }
            
            self.current_predictions['scheme_a'] = predictions
            
            df = pd.DataFrame(predictions)
            
            # 创建图表
            fig_risk = create_risk_curve_plot(
                time_axis, 
                np.array(displacements),
                np.array(risk_scores),
                risk_levels,
                title="方案A: 光流跟踪 - 风险预测曲线"
            )
            
            # 位移验证图（如果有传感器数据）
            fig_disp = create_displacement_validation_plot(
                time_axis,
                np.array(displacements),
                None
            )
            
            summary = f"""
            ### 方案A 分析完成
            
            - 总帧数: {len(frames)}
            - 最大位移: {max(displacements):.2f} mm
            - 平均风险: {np.mean(risk_scores):.3f}
            - 最高风险等级: {max(set(risk_levels), key=risk_levels.count)}
            """
            
            return df, fig_risk, fig_disp, summary
            
        except Exception as e:
            import traceback
            return pd.DataFrame(), go.Figure(), go.Figure(), f"错误: {str(e)}\n{traceback.format_exc()}"
    
    def run_all_schemes(self, video_path: str, sensor_path: Optional[str] = None):
        """运行所有三个方案并对比"""
        results = {}
        
        # 方案A
        df_a, fig_a, fig_d, _ = self.run_scheme_a(video_path)
        if len(df_a) > 0:
            results['方案A-光流跟踪'] = {
                'risk': df_a['risk_score'].values,
                'displacement': df_a['displacement'].values
            }
        
        # 方案B和C需要更多数据和预训练，这里提供说明
        info = """
        ### 多方案对比
        
        **方案A (光流跟踪)**: ✅ 已完成
        - 基于传统计算机视觉方法
        - 无需训练，可直接使用
        - 需要校准像素-毫米转换系数
        
        **方案B (多模态融合)**: ⏸️ 需要预训练
        - 需要已对齐的视频和传感器数据
        - 需要训练深度神经网络
        - 当前数据量(4个视频)可能不足以训练
        
        **方案C (端到端视频)**: ⏸️ 需要预训练
        - 需要大量标注视频数据
        - 建议先用自监督方法预训练
        - 当前数据量不足以直接训练
        
        **建议**: 先使用方案A进行初步分析，
        收集更多数据后可以训练方案B和C。
        """
        
        if len(results) > 0:
            time_axis = df_a['time'].values
            fig_compare = create_comparison_plot(time_axis, results)
        else:
            fig_compare = go.Figure()
        
        return fig_compare, info
    
    def run_scheme_b(
        self,
        video_path: str,
        sensor_path: str = None,
        model_path: str = None
    ):
        """
        运行方案B: 多模态融合
        """
        try:
            # 初始化模型
            if self.scheme_b_model is None:
                self.scheme_b_model = SchemeBPredictor(
                    model_path=model_path,
                    device=self.device
                )
            
            # 预测
            results = self.scheme_b_model.predict(video_path, sensor_path)
            
            # 创建DataFrame
            df = pd.DataFrame({
                'frame': results['frame'],
                'time': results['time'],
                'displacement': results['displacement'],
                'risk_score': results['risk_score'],
                'risk_level': results['risk_level']
            })
            
            # 创建可视化
            fig_risk = create_risk_curve_plot(
                np.array(results['time']),
                np.array(results['displacement']),
                np.array(results['risk_score']),
                results['risk_level'],
                title="方案B: 多模态融合 - 风险预测曲线"
            )
            
            fig_disp = create_displacement_validation_plot(
                np.array(results['time']),
                np.array(results['displacement']),
                None
            )
            
            summary = f"""
            ### 方案B (多模态融合) 分析完成
            
            - 总帧数: {len(results['frame'])}
            - 最大位移: {max(results['displacement']):.2f} mm
            - 平均风险: {np.mean(results['risk_score']):.3f}
            - 最高风险等级: {max(set(results['risk_level']), key=results['risk_level'].count)}
            """
            
            return df, fig_risk, fig_disp, summary
            
        except Exception as e:
            import traceback
            return pd.DataFrame(), go.Figure(), go.Figure(), f"错误: {str(e)}\n{traceback.format_exc()}"
    
    def run_scheme_c(
        self,
        video_path: str,
        model_path: str = None,
        use_temporal_agg: bool = False
    ):
        """
        运行方案C: 端到端视频预测
        """
        try:
            # 初始化模型
            if self.scheme_c_model is None:
                self.scheme_c_model = SchemeCPredictor(
                    model_path=model_path,
                    device=self.device
                )
            
            # 预测
            if use_temporal_agg:
                results = self.scheme_c_model.predict_with_temporal_aggregation(video_path)
            else:
                results = self.scheme_c_model.predict(video_path)
            
            # 创建DataFrame
            df = pd.DataFrame({
                'frame': results['frame'],
                'time': results['time'],
                'displacement': results['displacement'],
                'risk_score': results['risk_score'],
                'risk_level': results['risk_level']
            })
            
            # 创建可视化
            fig_risk = create_risk_curve_plot(
                np.array(results['time']),
                np.array(results['displacement']),
                np.array(results['risk_score']),
                results['risk_level'],
                title="方案C: 端到端视频 - 风险预测曲线"
            )
            
            fig_disp = create_displacement_validation_plot(
                np.array(results['time']),
                np.array(results['displacement']),
                None
            )
            
            summary = f"""
            ### 方案C (端到端视频) 分析完成
            
            - 总帧数: {len(results['frame'])}
            - 最大位移: {max(results['displacement']):.2f} mm
            - 平均风险: {np.mean(results['risk_score']):.3f}
            - 最高风险等级: {max(set(results['risk_level']), key=results['risk_level'].count)}
            - 时序聚合: {'启用' if use_temporal_agg else '禁用'}
            """
            
            return df, fig_risk, fig_disp, summary
            
        except Exception as e:
            import traceback
            return pd.DataFrame(), go.Figure(), go.Figure(), f"错误: {str(e)}\n{traceback.format_exc()}"


def create_main_ui():
    """创建主UI"""
    app = RiskPredictorApp()
    
    with gr.Blocks(title="手术视频风险预测系统") as demo:
        gr.Markdown("# 🏥 手术视频风险预测系统")
        gr.Markdown("基于橡皮条形变视频的风险评估")
        
        with gr.Tab("方案A: 光流跟踪"):
            gr.Markdown("""
            ### 基于光流和特征跟踪的位移估计
            
            该方案使用计算机视觉方法跟踪橡皮条形变，无需深度学习训练。
            适合当前数据量较少的情况。
            """)
            
            with gr.Row():
                with gr.Column(scale=1):
                    video_input_a = gr.Textbox(
                        label="视频文件路径",
                        placeholder="/path/to/video.mp4"
                    )
                    
                    gr.Markdown("#### ROI设置 (橡皮条区域)")
                    with gr.Row():
                        roi_x = gr.Number(label="X", value=62, precision=0)
                        roi_y = gr.Number(label="Y", value=12, precision=0)
                    with gr.Row():
                        roi_w = gr.Number(label="宽度", value=100, precision=0)
                        roi_h = gr.Number(label="高度", value=200, precision=0)
                    
                    pixel_scale = gr.Slider(
                        label="像素-毫米转换系数",
                        minimum=0.01,
                        maximum=2.0,
                        value=0.5,
                        step=0.01,
                        info="每像素对应的实际毫米数，需要根据标定确定"
                    )
                    
                    use_dense = gr.Checkbox(
                        label="使用稠密光流",
                        value=False,
                        info="当特征点跟踪不稳定时启用"
                    )
                    
                    smooth = gr.Slider(
                        label="平滑窗口",
                        minimum=1,
                        maximum=20,
                        value=5,
                        step=1
                    )
                    
                    run_btn_a = gr.Button("开始分析", variant="primary")
                    
                    summary_a = gr.Markdown("")
                
                with gr.Column(scale=2):
                    risk_plot_a = gr.Plot(label="风险预测曲线")
                    disp_plot_a = gr.Plot(label="位移估计")
            
            with gr.Row():
                results_df_a = gr.DataFrame(label="预测结果")
        
        with gr.Tab("方案B: 多模态融合"):
            gr.Markdown("""
            ### 基于深度学习的多模态风险预测
            
            该方案融合视频时空特征和传感器时序特征，使用3D CNN + LSTM + 注意力机制。
            需要预训练模型，首次使用请先训练或加载预训练权重。
            """)
            
            with gr.Row():
                with gr.Column(scale=1):
                    video_input_b = gr.Textbox(
                        label="视频文件路径",
                        placeholder="/path/to/video.mp4"
                    )
                    
                    sensor_input_b = gr.Textbox(
                        label="传感器数据路径 (可选)",
                        placeholder="/path/to/sensor.csv",
                        info="CSV格式，包含位移和力值数据"
                    )
                    
                    model_path_b = gr.Textbox(
                        label="模型权重路径 (可选)",
                        placeholder="./outputs/models/scheme_b_best.pth",
                        info="不指定则使用随机初始化"
                    )
                    
                    gr.Markdown("""
                    **模型训练**:
                    ```bash
                    python train.py --scheme b --use_synthetic
                    ```
                    """)
                    
                    run_btn_b = gr.Button("开始分析", variant="primary")
                    summary_b = gr.Markdown("")
                
                with gr.Column(scale=2):
                    risk_plot_b = gr.Plot(label="风险预测曲线")
                    disp_plot_b = gr.Plot(label="位移估计")
            
            with gr.Row():
                results_df_b = gr.DataFrame(label="预测结果")
        
        with gr.Tab("方案C: 端到端视频"):
            gr.Markdown("""
            ### 基于Video Transformer的端到端风险预测
            
            该方案使用Video Transformer直接从视频预测风险，无需显式位移估计。
            支持时序聚合以获得更平滑的结果。
            """)
            
            with gr.Row():
                with gr.Column(scale=1):
                    video_input_c = gr.Textbox(
                        label="视频文件路径",
                        placeholder="/path/to/video.mp4"
                    )
                    
                    model_path_c = gr.Textbox(
                        label="模型权重路径 (可选)",
                        placeholder="./outputs/models/scheme_c_best.pth",
                        info="不指定则使用随机初始化"
                    )
                    
                    use_temporal_agg = gr.Checkbox(
                        label="使用时序聚合",
                        value=False,
                        info="启用后结果更平滑但计算较慢"
                    )
                    
                    gr.Markdown("""
                    **模型训练**:
                    ```bash
                    python train.py --scheme c --use_synthetic
                    ```
                    """)
                    
                    run_btn_c = gr.Button("开始分析", variant="primary")
                    summary_c = gr.Markdown("")
                
                with gr.Column(scale=2):
                    risk_plot_c = gr.Plot(label="风险预测曲线")
                    disp_plot_c = gr.Plot(label="位移估计")
            
            with gr.Row():
                results_df_c = gr.DataFrame(label="预测结果")
        
        with gr.Tab("多方案对比"):
            gr.Markdown("""
            ### 三个方案的对比分析
            
            同时运行所有方案并对比结果。
            """)
            
            with gr.Row():
                with gr.Column(scale=1):
                    video_input_all = gr.Textbox(
                        label="视频文件路径",
                        placeholder="/path/to/video.mp4"
                    )
                    sensor_input_all = gr.Textbox(
                        label="传感器数据路径 (可选)",
                        placeholder="/path/to/sensor.csv"
                    )
                    run_btn_all = gr.Button("运行所有方案", variant="primary")
                    info_all = gr.Markdown("")
                
                with gr.Column(scale=2):
                    compare_plot = gr.Plot(label="方案对比")
        
        with gr.Tab("时间对齐工具"):
            gr.Markdown("""
            ### 视频与传感器数据时间对齐
            
            如果视频和传感器数据未对齐，请使用此工具。
            """)
            gr.Markdown("点击以下链接打开对齐工具:")
            gr.Markdown("[打开时间对齐工具 ➡️](http://localhost:7861)")
        
        with gr.Tab("使用说明"):
            gr.Markdown("""
            ## 使用说明
            
            ### 1. 数据准备
            - **视频**: 手术过程的视频文件（MP4格式）
            - **传感器数据**: 应力应变数据（CSV格式）
            
            ### 2. 参数设置
            - **ROI设置**: 框选橡皮条所在的区域
            - **像素-毫米转换**: 需要预先标定，可使用已知长度的物体进行校准
            
            ### 3. 分析流程
            1. 在"时间对齐工具"中对齐视频和传感器数据
            2. 在"方案A"中加载视频并设置ROI
            3. 点击"开始分析"获取风险曲线
            4. 在"多方案对比"中查看综合分析
            
            ### 4. 风险阈值说明
            | 位移区间 | 风险等级 | 说明 |
            |---------|---------|------|
            | 0-15mm | 低风险 | 弹性形变区 |
            | 15-35mm | 中风险 | 塑性形变开始 |
            | 35-45mm | 高风险 | 接近承载极限 |
            | 45-50mm | 极高风险 | 材料即将失效 |
            | >50mm | 材料失效 | 危险状态 |
            
            ### 5. 注意事项
            - 确保视频中有清晰的橡皮条可见
            - ROI应完全包含橡皮条
            - 像素-毫米转换系数对结果影响很大，请仔细标定
            """)
        
        # 绑定事件
        run_btn_a.click(
            fn=app.run_scheme_a,
            inputs=[video_input_a, roi_x, roi_y, roi_w, roi_h, 
                   pixel_scale, use_dense, smooth],
            outputs=[results_df_a, risk_plot_a, disp_plot_a, summary_a]
        )
        
        run_btn_b.click(
            fn=app.run_scheme_b,
            inputs=[video_input_b, sensor_input_b, model_path_b],
            outputs=[results_df_b, risk_plot_b, disp_plot_b, summary_b]
        )
        
        run_btn_c.click(
            fn=app.run_scheme_c,
            inputs=[video_input_c, model_path_c, use_temporal_agg],
            outputs=[results_df_c, risk_plot_c, disp_plot_c, summary_c]
        )
        
        run_btn_all.click(
            fn=app.run_all_schemes,
            inputs=[video_input_all, sensor_input_all],
            outputs=[compare_plot, info_all]
        )
    
    return demo


def launch_main_ui(server_port: int = 7860, share: bool = False):
    """启动主UI"""
    demo = create_main_ui()
    demo.launch(server_port=server_port, share=share, inbrowser=True)


if __name__ == "__main__":
    launch_main_ui()
