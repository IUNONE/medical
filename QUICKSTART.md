# 快速开始指南

本指南帮助您快速上手使用手术视频风险预测模型的三套方案。

## 环境准备

```bash
# 安装依赖
pip install -r requirements.txt
```

## 方案选择建议

| 场景 | 推荐方案 | 原因 |
|-----|---------|------|
| 数据量小（<10个视频） | 方案A | 无需训练，直接可用 |
| 有传感器数据 | 方案B | 融合多模态信息，更准确 |
| 无传感器数据 | 方案C | 纯视频分析，端到端预测 |
| 需要可解释性 | 方案A | 光流可视化，直观理解 |
| 追求最高精度 | 方案B/C | 深度学习潜力更大 |

## 方案A：光流跟踪（立即可用）

### Web界面
```bash
python main.py --mode ui
# 访问 http://localhost:7860
# 选择"方案A"标签页，上传视频并设置参数
```

### 命令行
```bash
python main.py --mode scheme_a \
    --video ./datas/video.mp4 \
    --roi_x 62 --roi_y 12 \
    --roi_w 100 --roi_h 200 \
    --pixel_scale 0.5
```

## 方案B/C：深度学习方法

由于深度学习模型需要权重文件，我们有几种启动方式：

### 方式1：使用合成数据快速训练（推荐）

```bash
# 训练方案B（约5-10分钟）
python train.py --scheme b --use_synthetic --epochs 30

# 训练方案C（约10-15分钟）
python train.py --scheme c --use_synthetic --epochs 30

# 运行推理
python main.py --mode scheme_b --video ./datas/video.mp4
python main.py --mode scheme_c --video ./datas/video.mp4
```

### 方式2：创建占位权重（立即使用）

```bash
# 创建随机初始化的权重
python scripts/init_models.py --all

# 现在可以直接运行（但预测结果可能不准确）
python main.py --mode scheme_b --video ./datas/video.mp4
python main.py --mode scheme_c --video ./datas/video.mp4
```

### 方式3：使用Web界面

```bash
python main.py --mode ui
```

在"方案B"或"方案C"标签页中：
1. 输入视频路径
2. 输入模型权重路径（可选，默认查找 `./outputs/models/`）
3. 点击"开始分析"

## 快速测试

```bash
# 创建测试数据目录
mkdir -p ./datas ./outputs/models

# 如果没有真实视频，使用任何MP4文件测试

# 1. 初始化模型权重
python scripts/init_models.py --all --pretrain --epochs 5

# 2. 测试方案A
python main.py --mode scheme_a --video ./datas/your_video.mp4

# 3. 测试方案B
python main.py --mode scheme_b --video ./datas/your_video.mp4

# 4. 测试方案C
python main.py --mode scheme_c --video ./datas/your_video.mp4
```

## 训练优化建议

### 使用真实数据（如有）

```bash
# 数据准备
# ./datas/
#   ├── video1.mp4
#   ├── video1.csv    # 传感器数据（同名）
#   ├── video2.mp4
#   └── video2.csv

# 训练方案B
python train.py --scheme b \
    --data_dir ./datas \
    --epochs 100 \
    --batch_size 2 \
    --val_split 0.25

# 训练方案C
python train.py --scheme c \
    --data_dir ./datas \
    --epochs 100 \
    --batch_size 2
```

### 小样本训练技巧

当前数据量小（4个视频），建议：

1. **使用合成数据预训练**
   ```bash
   python train.py --scheme b --use_synthetic --synthetic_samples 2000 --epochs 50
   ```

2. **数据增强**
   - 训练脚本已内置空间/时间/颜色增强
   - 自动应用随机翻转、旋转、颜色抖动

3. **迁移学习**
   - 先在大规模合成数据上预训练
   - 再用真实数据微调
   ```bash
   # 第一步：合成数据预训练
   python train.py --scheme b --use_synthetic --epochs 50
   
   # 第二步：真实数据微调
   python train.py --scheme b --data_dir ./datas --resume ./outputs/models/scheme_b_best.pth --epochs 20
   ```

## 故障排除

### 模型权重找不到
```bash
# 错误：Model file not found
# 解决：创建初始化权重
python scripts/init_models.py --all
```

### CUDA内存不足
```bash
# 错误：CUDA out of memory
# 解决：减小batch_size
python train.py --scheme b --batch_size 1
```

### 视频无法加载
```bash
# 检查视频格式
ffmpeg -i your_video.mp4

# 转换为标准格式
ffmpeg -i input.avi -c:v libx264 -pix_fmt yuv420p output.mp4
```

## 性能对比

三种方案的特点对比：

| 特性 | 方案A | 方案B | 方案C |
|-----|-------|-------|-------|
| 速度 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ |
| 精度 | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| 数据需求 | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐ |
| 可解释性 | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐ |
| 易用性 | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |

## 下一步

1. **收集真实数据**：录制更多橡皮条拉伸视频和对应的传感器数据
2. **标注数据**：为视频片段标注真实的风险等级
3. **模型优化**：使用真实数据重新训练方案B和C
4. **方案对比**：运行所有三个方案，对比结果差异

更多详细信息请参阅 [README.md](./README.md)
