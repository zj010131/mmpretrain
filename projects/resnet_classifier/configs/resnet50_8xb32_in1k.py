# Copyright (c) OpenMMLab. All rights reserved.
"""
ResNet50分类网络配置文件 - ImageNet-1K数据集
使用8个GPU，每个GPU batch size为32
"""

# 继承基础的ResNet50配置
_base_ = 'mmpretrain::resnet/resnet50_8xb32_in1k.py'

# 导入自定义模块
custom_imports = dict(imports='models', allow_failed_imports=False)

# 修改模型配置，使用自定义的MyResNet
model = dict(
    type='ImageClassifier',
    backbone=dict(
        type='MyResNet',  # 使用自定义的ResNet
        depth=50,
        num_stages=4,
        out_indices=(3, ),  # 只输出最后一个stage
        style='pytorch'),
    neck=dict(type='GlobalAveragePooling'),
    head=dict(
        type='LinearClsHead',
        num_classes=1000,
        in_channels=2048,  # ResNet50最后一层通道数
        loss=dict(type='CrossEntropyLoss', loss_weight=1.0),
        topk=(1, 5),
    ))

# 数据预处理配置
data_preprocessor = dict(
    num_classes=1000,
    # ImageNet数据集的均值和标准差
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    to_rgb=True,
)

# 训练数据增强
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='RandomResizedCrop', scale=224),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='PackInputs'),
]

# 测试数据处理
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='ResizeEdge', scale=256, edge='short'),
    dict(type='CenterCrop', crop_size=224),
    dict(type='PackInputs'),
]

# 数据加载器配置
train_dataloader = dict(
    batch_size=32,
    num_workers=8,
    dataset=dict(
        type='ImageNet',
        data_root='data/imagenet',
        split='train',
        pipeline=train_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=True),
    persistent_workers=True,
)

val_dataloader = dict(
    batch_size=32,
    num_workers=8,
    dataset=dict(
        type='ImageNet',
        data_root='data/imagenet',
        split='val',
        pipeline=test_pipeline),
    sampler=dict(type='DefaultSampler', shuffle=False),
    persistent_workers=True,
)

test_dataloader = val_dataloader

# 评估指标
val_evaluator = dict(type='Accuracy', topk=(1, 5))
test_evaluator = val_evaluator

# 优化器配置
optim_wrapper = dict(
    optimizer=dict(type='SGD', lr=0.1, momentum=0.9, weight_decay=0.0001))

# 学习率调度器
param_scheduler = dict(
    type='MultiStepLR', by_epoch=True, milestones=[30, 60, 90], gamma=0.1)

# 训练配置
train_cfg = dict(by_epoch=True, max_epochs=100, val_interval=1)
val_cfg = dict()
test_cfg = dict()

# 运行时配置
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=100),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=3),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='VisualizationHook', enable=False),
)

# 工作目录
work_dir = './work_dirs/resnet50_8xb32_in1k'
