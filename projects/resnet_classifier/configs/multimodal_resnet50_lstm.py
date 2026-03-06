# Copyright (c) OpenMMLab. All rights reserved.
"""
多模态分类网络配置文件
结合ResNet提取图像特征和LSTM提取时序特征
适用于同时包含图像和时序数据（如加速度）的分类任务
"""

# 导入自定义模块
custom_imports = dict(
    imports=['projects.resnet_classifier.models'],
    allow_failed_imports=False
)

# 模型配置
model = dict(
    type='MultiModalClassifier',
    # ResNet backbone用于提取图像特征
    backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(3, ),
        style='pytorch'),
    # 全局平均池化
    neck=dict(type='GlobalAveragePooling'),
    # LSTM特征提取器用于提取时序特征
    lstm_extractor=dict(
        type='LSTMFeatureExtractor',
        input_dim=2,  # 输入维度：垂向加速度 + 前向加速度
        hidden_dim=128,  # LSTM隐藏层维度
        num_layers=2,  # LSTM层数
        bidirectional=True,  # 双向LSTM
        dropout=0.3,  # dropout率
        output_dim=256  # 输出特征维度
    ),
    # 分类头
    head=dict(
        type='LinearClsHead',
        num_classes=5,  # 5个类别
        in_channels=2048 + 256,  # ResNet50输出2048 + LSTM输出256
        loss=dict(type='CrossEntropyLoss', loss_weight=1.0),
        topk=(1, ),  # 只计算top-1准确率
    ))

# 数据预处理配置
data_preprocessor = dict(
    type='ClsDataPreprocessor',
    num_classes=5,
    # ImageNet预训练模型的均值和标准差
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    to_rgb=True,
)

# 训练数据pipeline
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='RandomResizedCrop', scale=224),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='PackMultiModalInputs'),  # 使用自定义的打包函数
]

# 测试数据pipeline
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='ResizeEdge', scale=256, edge='short'),
    dict(type='CenterCrop', crop_size=224),
    dict(type='PackMultiModalInputs'),  # 使用自定义的打包函数
]

# 数据加载器配置
train_dataloader = dict(
    batch_size=16,  # 多模态数据可能需要较小的batch size
    num_workers=4,
    dataset=dict(
        type='MultiModalDataset',
        data_root='data/multimodal',  # 数据根目录
        ann_file='train_annotations.json',  # 训练集标注文件
        seq_length=100,  # 时序数据长度
        pipeline=train_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=True),
    persistent_workers=True,
)

val_dataloader = dict(
    batch_size=16,
    num_workers=4,
    dataset=dict(
        type='MultiModalDataset',
        data_root='data/multimodal',
        ann_file='val_annotations.json',  # 验证集标注文件
        seq_length=100,
        pipeline=test_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=False),
    persistent_workers=True,
)

test_dataloader = val_dataloader

# 评估指标
val_evaluator = dict(type='Accuracy', topk=(1, ))
test_evaluator = val_evaluator

# 优化器配置
optim_wrapper = dict(
    optimizer=dict(
        type='AdamW',  # 使用AdamW优化器
        lr=0.001,  # 学习率
        weight_decay=0.01))

# 学习率调度器
param_scheduler = [
    # 预热阶段
    dict(
        type='LinearLR',
        start_factor=0.001,
        by_epoch=True,
        begin=0,
        end=5,
        convert_to_iter_based=True),
    # 余弦退火
    dict(
        type='CosineAnnealingLR',
        T_max=95,
        by_epoch=True,
        begin=5,
        end=100)
]

# 训练配置
train_cfg = dict(by_epoch=True, max_epochs=100, val_interval=1)
val_cfg = dict()
test_cfg = dict()

# 默认运行时设置
default_scope = 'mmpretrain'

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=5, max_keep_ckpts=3),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='VisualizationHook', enable=False),
)

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)

vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='UniversalVisualizer', vis_backends=vis_backends, name='visualizer')

log_level = 'INFO'
load_from = None  # 可以加载ResNet预训练权重
resume = False

# 工作目录
work_dir = './work_dirs/multimodal_resnet50_lstm'

# 随机种子
randomness = dict(seed=42, deterministic=False)
