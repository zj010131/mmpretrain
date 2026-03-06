# Copyright (c) OpenMMLab. All rights reserved.
"""
ResNet18分类网络配置文件 - ImageNet-1K数据集
使用8个GPU，每个GPU batch size为32
ResNet18是一个轻量级的网络，适合快速实验
"""

# 继承基础的ResNet18配置
_base_ = 'mmpretrain::resnet/resnet18_8xb32_in1k.py'

# 导入自定义模块
custom_imports = dict(imports='models', allow_failed_imports=False)

# 修改模型配置，使用自定义的MyResNet
model = dict(
    type='ImageClassifier',
    backbone=dict(
        type='MyResNet',  # 使用自定义的ResNet
        depth=18,
        num_stages=4,
        out_indices=(3, ),  # 只输出最后一个stage
        style='pytorch'),
    neck=dict(type='GlobalAveragePooling'),
    head=dict(
        type='LinearClsHead',
        num_classes=1000,
        in_channels=512,  # ResNet18最后一层通道数
        loss=dict(type='CrossEntropyLoss', loss_weight=1.0),
        topk=(1, 5),
    ))

# 工作目录
work_dir = './work_dirs/resnet18_8xb32_in1k'
