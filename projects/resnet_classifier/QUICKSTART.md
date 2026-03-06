# 多模态分类器快速开始指南

本指南将帮助你快速上手使用ResNet+LSTM多模态分类器。

## 快速测试（使用示例数据）

### 1. 生成示例数据

```bash
# 激活虚拟环境
source .venv/bin/activate

# 生成示例数据
python projects/resnet_classifier/tools/generate_sample_data.py
```

这将在 `data/multimodal/` 目录下生成：
- 100个示例图像（5个类别，每类20个样本）
- 100个对应的时序数据文件
- 训练集和验证集的标注文件

### 2. 训练模型

```bash
# 激活虚拟环境
source .venv/bin/activate

# 单GPU训练
python tools/train.py projects/resnet_classifier/configs/multimodal_resnet50_lstm.py

# 多GPU训练（例如2卡）
bash tools/dist_train.sh projects/resnet_classifier/configs/multimodal_resnet50_lstm.py 2
```

**注意**：配置文件已经设置了正确的模块导入路径 `projects.resnet_classifier.models`，无需手动设置 PYTHONPATH。

### 3. 测试模型

```bash
# 激活虚拟环境
source .venv/bin/activate

# 测试模型
python tools/test.py projects/resnet_classifier/configs/multimodal_resnet50_lstm.py \
    work_dirs/multimodal_resnet50_lstm/epoch_100.pth
```

## 使用自己的数据

### 数据准备

#### 1. 组织数据结构

```
your_data/
├── images/
│   ├── class0/
│   │   ├── img_001.jpg
│   │   └── ...
│   ├── class1/
│   └── ...
└── sequences/
    ├── class0/
    │   ├── img_001.npy  # 对应img_001.jpg
    │   └── ...
    ├── class1/
    └── ...
```

#### 2. 准备时序数据

时序数据应该是形状为 `(seq_length, 2)` 的numpy数组：

```python
import numpy as np

# 示例：100个时间步，2个特征（垂向加速度，前向加速度）
sequence_data = np.array([
    [0.1, 0.2],  # 时间步0
    [0.15, 0.18],  # 时间步1
    # ... 更多时间步
])  # 形状: (100, 2)

# 保存为.npy文件
np.save('sequences/class0/img_001.npy', sequence_data)
```

#### 3. 创建标注文件

```bash
python projects/resnet_classifier/tools/create_annotations.py
```

或手动创建JSON文件：

```json
{
  "data_list": [
    {
      "img_path": "images/class0/img_001.jpg",
      "seq_path": "sequences/class0/img_001.npy",
      "gt_label": 0
    }
  ]
}
```

#### 4. 修改配置文件

编辑 `configs/multimodal_resnet50_lstm.py`：

```python
# 修改数据路径
train_dataloader = dict(
    dataset=dict(
        data_root='your_data',  # 改为你的数据路径
        ann_file='train_annotations.json',
        seq_length=100,  # 改为你的序列长度
        ...
    )
)

# 修改类别数
model = dict(
    head=dict(
        num_classes=5,  # 改为你的类别数
        ...
    )
)
```

### 训练技巧

#### 1. 使用预训练权重

```python
# 在配置文件中添加
load_from = 'https://download.openmmlab.com/mmclassification/v0/resnet/resnet50_8xb32_in1k_20210831-ea4938fc.pth'
```

#### 2. 调整学习率

```python
optim_wrapper = dict(
    optimizer=dict(
        type='AdamW',
        lr=0.0001,  # 降低学习率
        weight_decay=0.01
    )
)
```

#### 3. 数据增强

```python
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='RandomResizedCrop', scale=224),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='ColorJitter', brightness=0.2, contrast=0.2),  # 添加颜色抖动
    dict(type='PackInputs'),
]
```

## 模型推理

### Python API推理

```python
from mmpretrain import ImageClassificationInferencer
import numpy as np

# 初始化推理器
inferencer = ImageClassificationInferencer(
    model='projects/resnet_classifier/configs/multimodal_resnet50_lstm.py',
    pretrained='work_dirs/multimodal_resnet50_lstm/epoch_100.pth'
)

# 准备输入
image_path = 'path/to/image.jpg'
sequence_data = np.load('path/to/sequence.npy')  # (seq_length, 2)

# 推理
result = inferencer(
    inputs={
        'image': image_path,
        'sequence': sequence_data
    }
)

print(f"预测类别: {result['pred_class']}")
print(f"预测分数: {result['pred_score']}")
```

## 常见问题

### Q1: 时序数据长度不一致怎么办？

A: 数据集会自动处理：
- 太长：截断到 `seq_length`
- 太短：用0填充到 `seq_length`

### Q2: 如何修改LSTM参数？

A: 在配置文件中修改：

```python
lstm_extractor=dict(
    input_dim=2,        # 输入特征维度
    hidden_dim=256,     # 增大隐藏层维度
    num_layers=3,       # 增加层数
    bidirectional=True,
    dropout=0.5,        # 增大dropout
    output_dim=512      # 增大输出维度
)

# 记得同时修改head的in_channels
head=dict(
    in_channels=2048 + 512,  # ResNet输出 + LSTM输出
    ...
)
```

### Q3: 如何可视化训练过程？

A: 使用TensorBoard：

```bash
# 在配置文件中添加
vis_backends = [
    dict(type='LocalVisBackend'),
    dict(type='TensorboardVisBackend')
]

# 启动TensorBoard
tensorboard --logdir work_dirs/multimodal_resnet50_lstm
```

### Q4: 内存不足怎么办？

A: 尝试以下方法：
1. 减小batch size
2. 使用梯度累积
3. 使用混合精度训练（fp16）

```python
# 在配置文件中
train_dataloader = dict(
    batch_size=8,  # 减小batch size
    ...
)

# 使用fp16
optim_wrapper = dict(
    type='AmpOptimWrapper',  # 混合精度
    ...
)
```

## 进阶使用

### 自定义特征融合方式

修改 `models/multimodal_classifier.py` 中的 `extract_feat` 方法：

```python
def extract_feat(self, inputs):
    img_feat = self.backbone(inputs['image'])
    if self.neck is not None:
        img_feat = self.neck(img_feat)
    if isinstance(img_feat, tuple):
        img_feat = img_feat[0]
    
    seq_feat = self.lstm_extractor(inputs['sequence'])
    
    # 方式1: Concatenation（当前实现）
    fused_feat = torch.cat([img_feat, seq_feat], dim=1)
    
    # 方式2: 加权求和
    # fused_feat = 0.7 * img_feat + 0.3 * seq_feat
    
    # 方式3: 注意力机制
    # attention_weights = self.attention(img_feat, seq_feat)
    # fused_feat = attention_weights * img_feat + (1-attention_weights) * seq_feat
    
    return fused_feat
```

### 添加更多模态

可以继续添加其他类型的数据，例如音频、文本等。

## 性能优化建议

1. **数据加载优化**：增加 `num_workers`
2. **使用SSD存储数据**：提高I/O速度
3. **预计算特征**：对于固定的backbone，可以预先提取特征
4. **模型剪枝**：使用MMRazor进行模型压缩

## 相关资源

- [MMPreTrain文档](https://mmpretrain.readthedocs.io/)
- [ResNet论文](https://arxiv.org/abs/1512.03385)
- [LSTM论文](https://www.bioinf.jku.at/publications/older/2604.pdf)
