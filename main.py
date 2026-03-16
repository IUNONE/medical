#!/usr/bin/env python3
"""
手术视频风险预测模型 - 主入口

三套方案:
A: 传统CV方法（光流/跟踪 + 位移估计）
B: 多模态融合（视频 + 应力应变）
C: 端到端视频风险预测

使用方法:
    python main.py --mode ui          # 启动Web界面
    python main.py --mode align       # 启动时间对齐工具
    python main.py --mode scheme_a --video path/to/video.mp4  # 运行方案A
    python main.py --mode scheme_b --video path/to/video.mp4 --sensor path/to/sensor.csv  # 运行方案B
    python main.py --mode scheme_c --video path/to/video.mp4  # 运行方案C
    python main.py --mode train --scheme b  # 训练方案B
    python main.py --mode train --scheme c --use_synthetic  # 使用合成数据训练方案C
"""

import argparse
import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import torch


def main():
    parser = argparse.ArgumentParser(description="手术视频风险预测模型")
    
    parser.add_argument(
        '--mode',
        type=str,
        default='ui',
        choices=['ui', 'align', 'scheme_a', 'scheme_b', 'scheme_c', 'all', 'train'],
        help='运行模式: ui=主界面, align=时间对齐, scheme_a/b/c=运行单个方案, all=运行所有方案, train=训练模型'
    )
    
    parser.add_argument(
        '--scheme',
        type=str,
        choices=['b', 'c'],
        help='训练方案 (仅用于train模式): b=多模态融合, c=端到端视频'
    )
    
    # 视频和传感器数据路径
    parser.add_argument('--video', type=str, help='视频文件路径')
    parser.add_argument('--sensor', type=str, help='传感器CSV文件路径')
    
    # ROI参数
    parser.add_argument('--roi_x', type=int, default=62, help='ROI x坐标')
    parser.add_argument('--roi_y', type=int, default=12, help='ROI y坐标')
    parser.add_argument('--roi_w', type=int, default=100, help='ROI宽度')
    parser.add_argument('--roi_h', type=int, default=200, help='ROI高度')
    
    # 校准参数
    parser.add_argument('--pixel_scale', type=float, default=0.5, help='像素到毫米转换系数')
    
    # 输出设置
    parser.add_argument('--output', type=str, default='./outputs', help='输出目录')
    parser.add_argument('--port', type=int, default=7860, help='UI端口号')
    
    # 模型路径
    parser.add_argument('--model_path', type=str, default=None,
                       help='模型权重路径，用于scheme_b和scheme_c的推理')
    
    # 训练相关
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=4, help='批次大小')
    parser.add_argument('--lr', type=float, default=0.0001, help='学习率')
    parser.add_argument('--use_synthetic', action='store_true',
                       help='使用合成数据进行训练')
    parser.add_argument('--data_dir', type=str, default='./datas',
                       help='数据目录（用于训练）')
    parser.add_argument('--resume', type=str, default=None,
                       help='恢复训练的检查点路径')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("手术视频风险预测模型")
    print("=" * 60)
    print(f"模式: {args.mode}")
    
    if args.mode == 'ui':
        # 启动主UI
        print("\n启动主界面...")
        print(f"访问地址: http://localhost:{args.port}")
        print("时间对齐工具: http://localhost:7861")
        print("\n提示: 如果端口被占用，可以使用 --port 指定其他端口")
        
        from scripts.main_ui import launch_main_ui
        from scripts.alignment_ui import launch_alignment_ui
        import threading
        
        # 在两个线程中启动UI
        def start_alignment():
            launch_alignment_ui(server_port=7861, share=False)
        
        alignment_thread = threading.Thread(target=start_alignment, daemon=True)
        alignment_thread.start()
        
        launch_main_ui(server_port=args.port, share=False)
        
    elif args.mode == 'align':
        # 单独启动对齐工具
        print("\n启动时间对齐工具...")
        print(f"访问地址: http://localhost:{args.port}")
        
        from scripts.alignment_ui import launch_alignment_ui
        launch_alignment_ui(server_port=args.port, share=False)
        
    elif args.mode == 'scheme_a':
        # 运行方案A
        if not args.video:
            print("错误: 请提供视频路径 (--video)")
            return
        
        print(f"\n运行方案A: 光流跟踪")
        print(f"视频: {args.video}")
        print(f"ROI: ({args.roi_x}, {args.roi_y}, {args.roi_w}, {args.roi_h})")
        print(f"像素比例: {args.pixel_scale} mm/pixel")
        
        from scripts.main_ui import RiskPredictorApp
        
        app = RiskPredictorApp()
        df, fig_risk, fig_disp, summary = app.run_scheme_a(
            video_path=args.video,
            roi_x=args.roi_x,
            roi_y=args.roi_y,
            roi_w=args.roi_w,
            roi_h=args.roi_h,
            pixel_to_mm=args.pixel_scale
        )
        
        # 保存结果
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        video_name = Path(args.video).stem
        csv_path = output_dir / f"{video_name}_scheme_a_results.csv"
        df.to_csv(csv_path, index=False)
        
        fig_risk.write_html(output_dir / f"{video_name}_scheme_a_risk.html")
        fig_disp.write_html(output_dir / f"{video_name}_scheme_a_displacement.html")
        
        print(f"\n结果已保存到: {output_dir}")
        print(summary)
        
    elif args.mode == 'scheme_b':
        # 运行方案B
        if not args.video:
            print("错误: 请提供视频路径 (--video)")
            return
        
        print(f"\n运行方案B: 多模态融合")
        print(f"视频: {args.video}")
        if args.sensor:
            print(f"传感器数据: {args.sensor}")
        else:
            print("警告: 未提供传感器数据，将使用零填充")
        
        from scripts.scheme_b_inference import SchemeBPredictor
        
        predictor = SchemeBPredictor(
            model_path=args.model_path,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
        
        results = predictor.predict(args.video, args.sensor)
        
        # 保存结果
        import pandas as pd
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        video_name = Path(args.video).stem
        df = pd.DataFrame({
            'frame': results['frame'],
            'time': results['time'],
            'displacement': results['displacement'],
            'risk_score': results['risk_score'],
            'risk_level': results['risk_level']
        })
        
        csv_path = output_dir / f"{video_name}_scheme_b_results.csv"
        df.to_csv(csv_path, index=False)
        
        # 创建可视化图表
        from scripts.visualization import create_risk_curve_plot
        import plotly.graph_objects as go
        import numpy as np
        
        fig = create_risk_curve_plot(
            np.array(results['time']),
            np.array(results['displacement']),
            np.array(results['risk_score']),
            results['risk_level'],
            title="方案B: 多模态融合 - 风险预测曲线"
        )
        fig.write_html(output_dir / f"{video_name}_scheme_b_risk.html")
        
        print(f"\n结果已保存到: {output_dir}")
        print(f"平均风险: {np.mean(results['risk_score']):.3f}")
        print(f"最高风险等级: {max(set(results['risk_level']), key=results['risk_level'].count)}")
        
    elif args.mode == 'scheme_c':
        # 运行方案C
        if not args.video:
            print("错误: 请提供视频路径 (--video)")
            return
        
        print(f"\n运行方案C: 端到端视频预测")
        print(f"视频: {args.video}")
        
        import torch
        from scripts.scheme_c_inference import SchemeCPredictor
        
        predictor = SchemeCPredictor(
            model_path=args.model_path,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
        
        results = predictor.predict(args.video)
        
        # 保存结果
        import pandas as pd
        import numpy as np
        from scripts.visualization import create_risk_curve_plot
        
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        video_name = Path(args.video).stem
        df = pd.DataFrame({
            'frame': results['frame'],
            'time': results['time'],
            'displacement': results['displacement'],
            'risk_score': results['risk_score'],
            'risk_level': results['risk_level']
        })
        
        csv_path = output_dir / f"{video_name}_scheme_c_results.csv"
        df.to_csv(csv_path, index=False)
        
        # 创建可视化图表
        fig = create_risk_curve_plot(
            np.array(results['time']),
            np.array(results['displacement']),
            np.array(results['risk_score']),
            results['risk_level'],
            title="方案C: 端到端视频 - 风险预测曲线"
        )
        fig.write_html(output_dir / f"{video_name}_scheme_c_risk.html")
        
        print(f"\n结果已保存到: {output_dir}")
        print(f"平均风险: {np.mean(results['risk_score']):.3f}")
        print(f"最高风险等级: {max(set(results['risk_level']), key=results['risk_level'].count)}")
        
    elif args.mode == 'all':
        if not args.video:
            print("错误: 请提供视频路径 (--video)")
            return
        
        print(f"\n运行所有方案...")
        print(f"视频: {args.video}")
        
        from scripts.main_ui import RiskPredictorApp
        
        app = RiskPredictorApp()
        fig, info = app.run_all_schemes(args.video, args.sensor)
        
        # 保存结果
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        video_name = Path(args.video).stem
        fig.write_html(output_dir / f"{video_name}_comparison.html")
        
        print(f"\n结果已保存到: {output_dir}")
        print(info)
        
    elif args.mode == 'train':
        # 训练模式
        if not args.scheme:
            print("错误: 请指定训练方案 --scheme b 或 --scheme c")
            return
        
        print(f"\n开始训练方案 {args.scheme.upper()}")
        print(f"使用合成数据: {args.use_synthetic}")
        
        import subprocess
        cmd = [
            sys.executable, 'train.py',
            '--scheme', args.scheme,
            '--data_dir', args.data_dir,
            '--output_dir', args.output,
            '--epochs', str(args.epochs),
            '--batch_size', str(args.batch_size),
            '--lr', str(args.lr),
            '--device', 'cuda' if torch.cuda.is_available() else 'cpu'
        ]
        
        if args.use_synthetic:
            cmd.append('--use_synthetic')
        if args.resume:
            cmd.extend(['--resume', args.resume])
        
        subprocess.run(cmd)


if __name__ == '__main__':
    main()
