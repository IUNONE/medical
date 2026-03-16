# 手术视频风险预测模型

基于橡皮条形变视频的风险评估系统，用于手术过程中拉伸橡皮条的风险预警。

## 项目概述

本项目通过分析手术视频中橡皮条的形变情况，结合应力应变数据，实时预测手术风险等级。系统提供三套技术方案，适应不同数据量和精度要求。

## 项目结构

```
medical/
├── configs/
│   └── config.yaml          # 配置文件
├── models/
│   ├── __init__.py          # 模型模块初始化
│   ├── scheme_a/            # 方案A: 光流跟踪
│   │   ├── __init__.py
│   │   └── optical_flow_tracker.py
│   ├── scheme_b/            # 方案B: 多模态融合
│   │   ├── __init__.py
│   │   └── multimodal_fusion.py
│   └── scheme_c/            # 方案C: 端到端视频
│       ├── __init__.py
│       └── end_to_end_video.py
├── scripts/
│   ├── __init__.py
│   ├── utils.py             # 工具函数（风险配置、数据加载等）
│   ├── visualization.py     # 可视化模块
│   ├── data_preprocessing.py # 数据预处理
│   ├── main_ui.py           # 主UI界面
│   └── alignment_ui.py      # 时间对齐工具
├── datas/                   # 数据目录
├── outputs/                 # 输出目录
├── main.py                  # 主入口
├── requirements.txt         # 依赖
└── README.md                # 本文件
```

## 风险模型

### 风险阈值定义（基于客户需求）

| 位移区间 | 风险等级 | 颜色 | 说明 |
|---------|---------|------|------|
| 0-15mm | 低风险 | 🟢 绿色 | 低位移区间，风险增长缓慢 |
| 15-35mm | 中风险 | 🟡 黄色 | 中位移区间，风险加速增长 |
| 35-45mm | 高风险 | 🟠 橙色 | 高位移区间，接近承载极限 |
| 45-50mm | 极高风险 | 🔴 红色 | 临界区，材料即将失效 |
| >50mm | 材料失效 | ⚫ 深红 | 材料完全失效 |

### 关键阈值点

- **15mm**：弹性与塑性的分界点，**中风险起始节点**
- **45mm**：材料承载能力峰值点，**高风险起始节点**
- **50mm**：材料完全失效临界点

### 风险增长特性

根据客户需求，风险增长特性如下：

1. **低位移区间（0–15 mm）**：风险增长缓慢，线性映射
2. **中位移区间（15–35 mm）**：风险加速增长，使用非线性映射（幂次1.5）
3. **高位移区间（35–50 mm）**：风险增长趋于饱和或继续加速

## 三套方案

### 方案A: 光流跟踪（推荐）
- **方法**：基于Lucas-Kanade光流跟踪橡皮条形变
- **优点**：无需训练，数据量要求低，可解释性强，实时性好
- **适用**：当前场景（4个视频）
- **输入**：视频 + ROI区域 + 像素-毫米转换系数
- **输出**：位移估计 + 风险分数 + 风险等级

### 方案B: 多模态融合
- **方法**：3D CNN提取视频特征 + LSTM处理传感器数据 + 注意力融合
- **优点**：融合多源信息，理论上更准确
- **适用**：有传感器数据辅助验证的场景
- **输入**：视频 + 传感器数据（位移、力值）
- **状态**：✅ 可用，支持训练和推理

### 方案C: 端到端视频
- **方法**：Video Transformer直接预测风险
- **优点**：端到端，无需显式位移估计，支持时序聚合
- **适用**：无传感器数据，纯视频分析
- **输入**：视频
- **状态**：✅ 可用，支持训练和推理

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动Web界面

```bash
# 启动主界面和对齐工具
python main.py --mode ui

# 主界面: http://localhost:7860
# 时间对齐工具: http://localhost:7861
```

### 3. 命令行运行各方案

**方案A (光流跟踪)**:
```bash
python main.py --mode scheme_a \
    --video /path/to/video.mp4 \
    --roi_x 62 --roi_y 12 \
    --roi_w 100 --roi_h 200 \
    --pixel_scale 0.5 \
    --output ./outputs
```

**方案B (多模态融合)**:
```bash
# 先训练模型（使用合成数据）
python train.py --scheme b --use_synthetic --epochs 50

# 或使用初始化脚本创建基础权重
python scripts/init_models.py --all

# 运行推理
python main.py --mode scheme_b \
    --video /path/to/video.mp4 \
    --sensor /path/to/sensor.csv \
    --model_path ./outputs/models/scheme_b_best.pth \
    --output ./outputs
```

**方案C (端到端视频)**:
```bash
# 先训练模型（使用合成数据）
python train.py --scheme c --use_synthetic --epochs 50

# 或使用初始化脚本创建基础权重
python scripts/init_models.py --all

# 运行推理
python main.py --mode scheme_c \
    --video /path/to/video.mp4 \
    --model_path ./outputs/models/scheme_c_best.pth \
    --output ./outputs
```

### 4. 模型训练

**使用合成数据预训练**（无需真实数据）：
```bash
# 训练方案B
python train.py --scheme b \
    --use_synthetic \
    --synthetic_samples 1000 \
    --epochs 100 \
    --batch_size 4

# 训练方案C
python train.py --scheme c \
    --use_synthetic \
    --synthetic_samples 1000 \
    --epochs 100 \
    --batch_size 4
```

**使用真实数据训练**（如有）：
```bash
# 准备数据到 ./datas 目录
# 视频文件: .mp4 或 .avi
# 传感器数据: .csv (与视频同名)

python train.py --scheme b \
    --data_dir ./datas \
    --epochs 100 \
    --batch_size 4 \
    --val_split 0.2
```

**初始化占位模型**（快速开始）：
```bash
# 创建随机初始化的模型权重
python scripts/init_models.py --all

# 或使用合成数据进行简单预训练
python scripts/init_models.py --all --pretrain --epochs 10
```

## 详细使用流程

### 1. 数据准备

准备以下数据：
- **视频文件**（MP4格式）：手术过程视频，需清晰显示橡皮条
- **传感器数据**（CSV格式）：包含位移、力值等（可选，用于验证）

传感器CSV格式示例：
```csv
time,displacement,force
0.0,0.0,0.0
0.02,0.1,0.5
0.04,0.3,1.2
...
```

支持的列名：
- 时间：`time`, `时间`, `timestamp`, `t`
- 位移：`displacement`, `位移`, `extension`, `mm`
- 力值：`force`, `力`, `stress`, `load`, `N`

### 2. 像素标定（关键步骤）

方案A需要**像素-毫米转换系数**，可通过以下方式获得：

**方法1：使用已知长度的参照物**
```python
from scripts.data_preprocessing import calibrate_pixel_scale

scale = calibrate_pixel_scale(
    video_path="/path/to/video.mp4",
    known_length_mm=50.0,  # 已知长度（毫米）
    point1=(100, 100),     # 参照物起点像素坐标
    point2=(200, 100)      # 参照物终点像素坐标
)
print(f"转换系数: {scale:.4f} mm/pixel")
```

**方法2：自动估计**
- 根据橡皮条初始长度估计（如橡皮条初始长度为50mm）
- 在视频中测量橡皮条像素长度，计算 `scale = 50 / pixel_length`

### 3. 设置ROI区域

ROI（感兴趣区域）应该完全包含橡皮条：
- 使用自动检测：`scripts/data_preprocessing.py` 中的 `AutoROIExtractor`
- 手动设置：在UI中输入 `(x, y, width, height)` 坐标

### 4. 时间对齐（如需要）

如果视频和传感器数据时间不同步：
1. 打开时间对齐工具：`http://localhost:7861`
2. 加载视频和传感器数据
3. 调整时间偏移和起始帧
4. 预览对齐效果
5. 保存对齐后的数据

### 5. 风险预测

在Web界面中：
1. 选择"方案A: 光流跟踪"
2. 输入视频路径
3. 设置ROI参数（或使用自动检测）
4. 输入像素-毫米转换系数
5. 点击"开始分析"
6. 查看风险曲线和位移估计

## 输出结果

分析完成后，输出目录将包含：
- `*_scheme_a_results.csv`：预测结果表格（帧号、时间、位移、风险分数、风险等级）
- `*_scheme_a_risk.html`：风险曲线交互式图表
- `*_scheme_a_displacement.html`：位移估计图表

CSV结果示例：
```csv
frame,time,displacement,risk_score,risk_level
0,0.0,0.0,0.0,低风险
1,0.033,0.5,0.008,低风险
...
100,3.33,35.2,0.612,高风险
```

## 验证与传感器数据对比

如有传感器数据，可通过以下方式验证视频估计的准确性：

```python
from scripts.visualization import create_displacement_validation_plot
import plotly.graph_objects as go

# 创建验证图
fig = create_displacement_validation_plot(
    time_axis=time_array,
    predicted_disp=video_displacement,
    sensor_disp=sensor_displacement
)
fig.write_html("validation.html")
```

验证指标：
- **MAE**（平均绝对误差）：视频估计与传感器测量的平均偏差
- **RMSE**（均方根误差）：综合误差度量

## 开发计划

- [x] 方案A: 光流跟踪实现
- [x] 方案B: 多模态融合模型架构 ✅ **已实现推理和训练**
- [x] 方案C: 端到端视频模型架构 ✅ **已实现推理和训练**
- [x] 可视化界面 ✅ **已支持三方案对比**
- [x] 时间对齐工具
- [x] 风险阈值配置（根据客户需求）
- [x] 方案B/C训练脚本 ✅ **支持合成数据训练**
- [ ] 实时预测支持
- [ ] 模型性能优化
- [ ] 收集真实数据优化模型

## 技术细节

### 光流跟踪原理

方案A使用Lucas-Kanade光流算法：
1. 在初始帧使用Shi-Tomasi角点检测选取跟踪点
2. 使用金字塔LK算法跟踪点在后续帧中的位置
3. 计算相对于初始位置的位移向量
4. 取y方向（假设橡皮条垂直拉伸）中值作为位移估计
5. 应用时序平滑减少噪声

### 风险分数计算

风险分数通过分段函数映射到位移：
```python
if displacement <= 15:
    risk = (disp / 15) * 0.25                    # 0-0.25
elif displacement <= 35:
    risk = 0.25 + (ratio ** 1.5) * 0.35          # 0.25-0.6
elif displacement <= 45:
    risk = 0.6 + ratio * 0.25                    # 0.6-0.85
elif displacement <= 50:
    risk = 0.85 + ratio * 0.14                   # 0.85-0.99
else:
    risk = 1.0                                    # 1.0
```

## 注意事项

1. **像素-毫米转换系数**：这是方案A的关键参数，建议用已知长度的物体进行标定
2. **ROI设置**：确保橡皮条完全在ROI区域内，避免跟踪到背景
3. **光照变化**：光流方法对光照敏感，建议使用稳定的照明条件
4. **数据量**：方案B和C需要更多数据才能有效训练
5. **橡胶条方向**：当前假设橡皮条主要沿垂直方向拉伸，如方向不同需调整 `get_mean_displacement` 方法

## 故障排除

### 视频无法加载
- 检查视频格式是否为MP4
- 检查视频路径是否正确
- 尝试使用绝对路径

### 跟踪点丢失
- 检查ROI是否包含橡皮条
- 尝试使用"稠密光流"选项
- 调整ROI大小，确保橡皮条占据主要区域

### 位移估计不准确
- 重新标定像素-毫米转换系数
- 检查橡皮条是否在跟踪过程中被遮挡
- 确保光照稳定，避免过曝或欠曝

## 需求分析与代码验证

### 客户需求回顾

1. **风险位移关系**：
   - 低位移区间（0–15 mm）：风险增长缓慢
   - 中位移区间（15–35 mm）：风险加速增长
   - 高位移区间（35–50 mm）：风险增长趋于饱和或继续加速

2. **风险阈值**：
   - 15mm：弹性与塑性的分界点，中风险起始节点
   - 45mm：材料承载能力峰值点，高风险起始节点
   - 超过50mm：材料完全失效，极高风险状态

### 代码验证结果

✅ **已实现**：
- 风险阈值配置与需求一致（`scripts/utils.py` 中的 `RiskConfig`）
- 风险区间划分符合需求（0-15/15-35/35-45/45-50/>50）
- 风险增长特性实现（低速线性、中速非线性加速）
- 光流跟踪算法实现（LK光流 + Shi-Tomasi角点）
- 多方案架构（A/B/C三套方案）

🔧 **已修复**：
- 导入路径错误（`main_ui.py` 中模型导入路径修正）
- 配置文件风险等级描述与代码统一

⏳ **待完善**：
- 方案B和C需要更多训练数据
- 实时预测功能待开发

## 引用

本项目使用了以下开源库：
- OpenCV: 计算机视觉
- PyTorch: 深度学习框架
- Gradio: Web界面
- Plotly: 可视化
- NumPy/Pandas: 数据处理

## 许可证

本项目仅供研究使用。
