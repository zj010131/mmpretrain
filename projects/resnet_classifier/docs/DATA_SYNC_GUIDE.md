# 图像-时序数据同步指南

本文档详细说明如何将连续的加速度时序数据与离散的图像数据进行同步。

## 问题背景

- **图像**: 瞬时快照，在特定时刻拍摄
- **加速度**: 连续采集的时序数据
- **目标**: 为每张图像找到对应的时序数据片段

## 同步策略

### 方法1: 时间窗口法（推荐）⭐

以图像拍摄时刻为参考点，提取前后一段时间的加速度数据。

```
图像时刻: t = 5.0秒
时间窗口: 1.0秒
模式: before（取图像之前的数据）

提取范围: [4.0s, 5.0s]
如果采样率100Hz → 100个数据点
结果形状: (100, 2)
```

**三种模式**:
- `before`: 取图像之前的数据 `[t-window, t]` - **推荐用于分类**
- `center`: 以图像为中心 `[t-window/2, t+window/2]`
- `after`: 取图像之后的数据 `[t, t+window]`

## 使用工具

### 快速测试

运行示例程序：

```bash
cd learn/mmlab/mmpretrain
python projects/resnet_classifier/tools/sync_timeseries_image.py
```

这将创建示例数据并演示同步过程。

### 实际使用

#### 步骤1: 准备时间戳文件

创建CSV文件 `timestamps.csv`，格式如下：

```csv
image_path,timestamp,label
images/class0/img_001.jpg,1.0,0
images/class0/img_002.jpg,2.5,0
images/class1/img_003.jpg,4.0,1
images/class1/img_004.jpg,5.5,1
```

**字段说明**:
- `image_path`: 图像相对路径
- `timestamp`: 图像拍摄时间戳（秒）
- `label`: 类别标签（0-4）

#### 步骤2: 准备加速度数据

将完整的连续加速度数据保存为numpy文件：

```python
import numpy as np

# 假设你有连续采集的加速度数据
# vertical: 垂向加速度
# forward: 前向加速度
acceleration = np.stack([vertical, forward], axis=1)  # (N, 2)

# 保存
np.save('full_acceleration.npy', acceleration)
```

**数据要求**:
- 形状: `(N, 2)` - N是总采样点数，2是特征维度
- 第一列: 垂向加速度
- 第二列: 前向加速度

#### 步骤3: 运行同步脚本

```bash
python projects/resnet_classifier/tools/sync_timeseries_image.py \
    --acceleration-file full_acceleration.npy \
    --timestamp-file timestamps.csv \
    --output-dir data/multimodal \
    --sampling-rate 100.0 \
    --window-size 1.0 \
    --mode before \
    --split-name train
```

**参数说明**:
- `--acceleration-file`: 完整加速度数据文件
- `--timestamp-file`: 时间戳CSV文件
- `--output-dir`: 输出目录
- `--sampling-rate`: 采样率（Hz），默认100
- `--window-size`: 时间窗口大小（秒），默认1.0
- `--mode`: 同步模式（before/center/after），默认before
- `--split-name`: 数据集名称（train/val/test）

#### 步骤4: 输出结果

脚本会生成：

```
data/multimodal/
├── sequences/
│   ├── train_seq_0000.npy  # (100, 2)
│   ├── train_seq_0001.npy
│   └── ...
└── train_annotations.json
```

**标注文件格式**:
```json
{
  "data_list": [
    {
      "img_path": "images/class0/img_001.jpg",
      "seq_path": "sequences/train_seq_0000.npy",
      "gt_label": 0,
      "timestamp": 1.0
    }
  ]
}
```

## 实际应用示例

### 场景1: 视频帧提取

如果你从视频中提取帧：

```python
import cv2
import numpy as np

# 1. 提取视频帧并记录时间戳
cap = cv2.VideoCapture('video.mp4')
fps = cap.get(cv2.CAP_PROP_FPS)

frame_info = []
frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # 每隔30帧保存一张图像
    if frame_idx % 30 == 0:
        timestamp = frame_idx / fps  # 计算时间戳
        img_path = f'images/frame_{frame_idx:06d}.jpg'
        cv2.imwrite(img_path, frame)
        
        frame_info.append({
            'path': img_path,
            'timestamp': timestamp,
            'label': 0  # 根据实际情况设置
        })
    
    frame_idx += 1

cap.release()

# 2. 保存时间戳文件
with open('timestamps.csv', 'w') as f:
    f.write('image_path,timestamp,label\n')
    for info in frame_info:
        f.write(f"{info['path']},{info['timestamp']},{info['label']}\n")
```

### 场景2: 同步采集系统

如果图像和加速度是同步采集的：

```python
# 采集时记录每张图像的精确时间戳
import time

start_time = time.time()
image_timestamps = []

# 采集图像
for i in range(num_images):
    image = capture_image()
    timestamp = time.time() - start_time
    save_image(image, f'img_{i}.jpg')
    image_timestamps.append(timestamp)

# 同时采集加速度数据
# acceleration_data 是连续采集的数据
```

## 参数选择建议

### 采样率 (sampling_rate)

根据你的加速度传感器实际采样率设置：
- 常见值: 50Hz, 100Hz, 200Hz, 1000Hz

### 时间窗口 (window_size)

根据任务特点选择：
- **0.5-1.0秒**: 捕捉瞬时状态，适合快速变化的场景
- **1.0-2.0秒**: 平衡瞬时和趋势，**推荐用于一般分类任务**
- **2.0-5.0秒**: 捕捉长期趋势，适合周期性运动

### 同步模式 (mode)

- **before**: 取图像之前的数据 - **推荐**
  - 理由: 历史数据导致了当前状态
  - 适用: 分类、状态识别
  
- **center**: 以图像为中心
  - 理由: 考虑前后上下文
  - 适用: 事件检测、异常识别
  
- **after**: 取图像之后的数据
  - 理由: 预测未来趋势
  - 适用: 预测任务

## 常见问题

### Q1: 时间戳如何获取？

**A**: 几种方法：
1. 从视频中提取: `timestamp = frame_index / fps`
2. 采集时记录: 使用系统时间戳
3. 从文件名解析: 如果文件名包含时间信息
4. 固定间隔: 如果是定期采集，`timestamp = index * interval`

### Q2: 加速度数据和图像不同步怎么办？

**A**: 需要找到它们的时间对应关系：
1. 如果有共同的起始时间，计算相对时间
2. 如果有时间戳，转换为相同的时间基准
3. 使用外部同步信号（如触发器）

### Q3: 边界情况如何处理？

**A**: 脚本会自动处理：
- 第一张图像前没有足够数据 → 使用边缘值填充
- 最后一张图像后没有足够数据 → 使用边缘值填充

### Q4: 如何验证同步是否正确？

**A**: 可视化检查：

```python
import numpy as np
import matplotlib.pyplot as plt

# 加载一个样本
sequence = np.load('sequences/train_seq_0000.npy')
timestamp = 1.0  # 对应的图像时间戳

# 绘制
plt.figure(figsize=(12, 4))
time_axis = np.linspace(timestamp-1.0, timestamp, len(sequence))
plt.plot(time_axis, sequence[:, 0], label='Vertical')
plt.plot(time_axis, sequence[:, 1], label='Forward')
plt.axvline(timestamp, color='r', linestyle='--', label='Image Time')
plt.xlabel('Time (s)')
plt.ylabel('Acceleration')
plt.legend()
plt.title(f'Sequence for image at t={timestamp}s')
plt.show()
```

## 完整工作流程

```bash
# 1. 准备数据
# - 提取视频帧或收集图像
# - 采集连续的加速度数据
# - 创建时间戳文件

# 2. 同步数据（训练集）
python tools/sync_timeseries_image.py \
    --acceleration-file data/raw/train_acceleration.npy \
    --timestamp-file data/raw/train_timestamps.csv \
    --output-dir data/multimodal \
    --sampling-rate 100 \
    --window-size 1.0 \
    --mode before \
    --split-name train

# 3. 同步数据（验证集）
python tools/sync_timeseries_image.py \
    --acceleration-file data/raw/val_acceleration.npy \
    --timestamp-file data/raw/val_timestamps.csv \
    --output-dir data/multimodal \
    --sampling-rate 100 \
    --window-size 1.0 \
    --mode before \
    --split-name val

# 4. 训练模型
cd ../../..  # 回到mmpretrain根目录
export PYTHONPATH=$PYTHONPATH:$(pwd)
mim train mmpretrain projects/resnet_classifier/configs/multimodal_resnet50_lstm.py
```

## 高级用法

### 自定义同步逻辑

如果需要更复杂的同步逻辑，可以直接使用Python API：

```python
from tools.sync_timeseries_image import TimeSeriesImageSynchronizer
import numpy as np

# 创建同步器
sync = TimeSeriesImageSynchronizer(
    sampling_rate=100.0,
    window_size=1.0,
    mode='before'
)

# 加载数据
full_acc = np.load('acceleration.npy')

# 为单张图像提取序列
sequence = sync.extract_sequence(full_acc, image_timestamp=5.0)
print(f"Extracted sequence shape: {sequence.shape}")
```

## 相关文档

- [README.md](../README.md): 项目总体说明
- [QUICKSTART.md](../QUICKSTART.md): 快速开始指南
- [multimodal_resnet50_lstm.py](../configs/multimodal_resnet50_lstm.py): 模型配置文件
