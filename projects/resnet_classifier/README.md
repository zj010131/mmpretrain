# ResNet Classifier Project

这是一个基于MMPreTrain的ResNet分类项目，支持单模态（纯图像）和多模态（图像+时序数据）分类。

## 项目结构

```
resnet_classifier/
├── configs/
│   ├── resnet18_8xb32_in1k.py          # ResNet18配置文件（单模态）
│   ├── resnet50_8xb32_in1k.py          # ResNet50配置文件（单模态）
│   └── multimodal_resnet50_lstm.py     # 多模态配置文件（ResNet+LSTM）
├── models/
│   ├── __init__.py
│   ├── my_resnet.py                    # 自定义ResNet模型
│   ├── lstm_extractor.py               # LSTM时序特征提取器
│   ├── multimodal_classifier.py        # 多模态分类器
│   └── multimodal_dataset.py           # 多模态数据集
├── tools/
│   ├── create_annotations.py           # 创建标注文件的工具脚本
│   ├── generate_sample_data.py         # 生成示例数据
│   └── sync_timeseries_image.py        # 图像-时序数据同步工具
├── docs/
│   └── DATA_SYNC_GUIDE.md              # 数据同步详细指南
├── README.md
└── QUICKSTART.md
```

## 使用方法

### 1. 设置环境变量

在使用之前，需要将当前目录添加到PYTHONPATH中，以便Python能找到自定义的模型代码：

```bash
cd learn/mmlab/mmpretrain
export PYTHONPATH=$PYTHONPATH:$(pwd)
```

### 2. 单模态图像分类

**训练ResNet模型:**

```bash
# 单GPU训练ResNet50
mim train mmpretrain projects/resnet_classifier/configs/resnet50_8xb32_in1k.py

# 多GPU训练 (例如8卡)
mim train mmpretrain projects/resnet_classifier/configs/resnet50_8xb32_in1k.py --launcher pytorch --gpus 8
```

**测试模型:**

```bash
mim test mmpretrain projects/resnet_classifier/configs/resnet50_8xb32_in1k.py --checkpoint $CHECKPOINT
```

### 3. 多模态分类（图像 + 时序数据）

> **重要提示**: 如果你有连续采集的加速度数据和离散的图像，需要先进行数据同步。
> 详细说明请参考 [数据同步指南](docs/DATA_SYNC_GUIDE.md)

#### 3.1 数据同步（图像是瞬时的，加速度是连续的）

如果你的数据是这样的：
- **图像**: 在不同时刻拍摄的离散图像
- **加速度**: 连续采集的时序数据

你需要使用同步工具将它们对应起来：

```bash
# 步骤1: 准备时间戳文件 (CSV格式)
# timestamps.csv:
# image_path,timestamp,label
# images/img_001.jpg,1.0,0
# images/img_002.jpg,2.5,0

# 步骤2: 运行同步脚本
python projects/resnet_classifier/tools/sync_timeseries_image.py \
    --acceleration-file full_acceleration.npy \
    --timestamp-file timestamps.csv \
    --output-dir data/multimodal \
    --sampling-rate 100.0 \
    --window-size 1.0 \
    --mode before \
    --split-name train
```

**同步原理**:
- 以图像拍摄时刻为参考点
- 提取该时刻前后一段时间的加速度数据
- 例如: 图像在t=5.0s拍摄，提取[4.0s, 5.0s]的加速度数据

详细说明和更多选项请查看 [数据同步指南](docs/DATA_SYNC_GUIDE.md)

#### 3.2 准备数据（如果已经是配对的）

多模态数据需要同时包含图像和时序数据。推荐的数据组织结构：

```
data/multimodal/
├── images/
│   ├── class0/
│   │   ├── sample_001.jpg
│   │   ├── sample_002.jpg
│   │   └── ...
│   ├── class1/
│   ├── class2/
│   ├── class3/
│   └── class4/
└── sequences/
    ├── class0/
    │   ├── sample_001.npy  # 对应sample_001.jpg的时序数据
    │   ├── sample_002.npy
    │   └── ...
    ├── class1/
    ├── class2/
    ├── class3/
    └── class4/
```

**时序数据格式：**
- 文件格式：`.npy`（numpy数组）或 `.txt`/`.csv`（文本文件）
- 数据形状：`(seq_length, 2)` - 2维表示垂向加速度和前向加速度
- 示例：100个时间步的加速度数据，形状为 `(100, 2)`

#### 3.3 创建标注文件

使用提供的工具脚本创建标注文件：

```bash
cd projects/resnet_classifier
python tools/create_annotations.py
```

或者手动创建JSON格式的标注文件：

```json
{
  "data_list": [
    {
      "img_path": "images/class0/sample_001.jpg",
      "seq_path": "sequences/class0/sample_001.npy",
      "gt_label": 0
    },
    {
      "img_path": "images/class1/sample_002.jpg",
      "seq_path": "sequences/class1/sample_002.npy",
      "gt_label": 1
    }
  ]
}
```

#### 3.4 训练多模态模型

```bash
# 单GPU训练
mim train mmpretrain projects/resnet_classifier/configs/multimodal_resnet50_lstm.py

# 多GPU训练
mim train mmpretrain projects/resnet_classifier/configs/multimodal_resnet50_lstm.py --launcher pytorch --gpus 4
```

#### 3.5 测试多模态模型

```bash
mim test mmpretrain projects/resnet_classifier/configs/multimodal_resnet50_lstm.py --checkpoint $CHECKPOINT
```

## 模型架构

### 多模态分类器架构

```
输入:
  - 图像: (batch_size, 3, 224, 224)
  - 时序数据: (batch_size, seq_length, 2)

处理流程:
  1. 图像 → ResNet50 → GlobalAvgPool → 特征向量 (2048维)
  2. 时序 → BiLSTM → 特征向量 (256维)
  3. Concatenate → 融合特征 (2304维)
  4. Linear分类头 → 5类输出

输出:
  - 类别预测: (batch_size, 5)
```

### 关键组件

1. **LSTMFeatureExtractor** (`models/lstm_extractor.py`):
   - 双向LSTM提取时序特征
   - 可配置隐藏层维度、层数、dropout等

2. **MultiModalClassifier** (`models/multimodal_classifier.py`):
   - 整合ResNet和LSTM
   - 特征融合（concatenation）
   - 统一的训练和推理接口

3. **MultiModalDataset** (`models/multimodal_dataset.py`):
   - 同时加载图像和时序数据
   - 自动处理序列长度（padding/truncation）
   - 支持多种时序数据格式

## 配置说明

在配置文件中可以调整以下参数：

```python
# LSTM配置
lstm_extractor=dict(
    input_dim=2,        # 输入维度（加速度的维度）
    hidden_dim=128,     # LSTM隐藏层维度
    num_layers=2,       # LSTM层数
    bidirectional=True, # 是否双向
    dropout=0.3,        # dropout率
    output_dim=256      # 输出特征维度
)

# 分类头配置
head=dict(
    num_classes=5,                    # 类别数
    in_channels=2048 + 256,           # ResNet输出 + LSTM输出
    loss=dict(type='CrossEntropyLoss')
)

# 数据集配置
dataset=dict(
    type='MultiModalDataset',
    seq_length=100,  # 时序数据长度
    ...
)
```

## 自定义和扩展

### 修改网络结构

1. **更换backbone**: 在配置文件中修改 `backbone` 参数，可以使用ResNet18/34/101等
2. **修改LSTM**: 调整 `lstm_extractor` 的参数
3. **更改融合方式**: 在 `MultiModalClassifier.extract_feat()` 中修改特征融合逻辑

### 添加新的模态

可以参考 `LSTMFeatureExtractor` 的实现，添加新的特征提取器来处理其他类型的数据。

## 注意事项

1. 确保图像和时序数据一一对应
2. 时序数据需要预处理为固定长度或使用padding
3. 多模态训练可能需要较小的batch size
4. 建议先用ImageNet预训练的ResNet权重初始化
