# Copyright (c) OpenMMLab. All rights reserved.
"""
多模态分类器 - 结合图像和时序数据
使用ResNet提取图像特征，LSTM提取时序特征，然后融合进行分类
"""
import numpy as np
import torch
import torch.nn as nn
from mmengine.model import BaseModel
from mmpretrain.registry import MODELS
from mmpretrain.structures import DataSample


@MODELS.register_module()
class MultiModalClassifier(BaseModel):
    """多模态分类器
    
    结合图像数据和时序数据进行分类。
    - 使用ResNet backbone提取图像特征
    - 使用LSTM提取时序信号特征
    - 将两种特征concatenate后通过分类头输出结果
    
    Args:
        backbone (dict): ResNet backbone配置
        lstm_extractor (dict): LSTM特征提取器配置
        neck (dict, optional): Neck配置（如GlobalAveragePooling）
        head (dict): 分类头配置
        data_preprocessor (dict, optional): 数据预处理器配置
        init_cfg (dict, optional): 初始化配置
    """
    
    def __init__(self,
                 backbone,
                 lstm_extractor,
                 neck=None,
                 head=None,
                 data_preprocessor=None,
                 init_cfg=None):
        
        if data_preprocessor is None:
            data_preprocessor = {}
        
        super().__init__(
            init_cfg=init_cfg,
            data_preprocessor=data_preprocessor)
        
        # 构建图像backbone (ResNet)
        self.backbone = MODELS.build(backbone)
        
        # 构建neck（如果有）
        if neck is not None:
            self.neck = MODELS.build(neck)
        else:
            self.neck = None
        
        # 构建LSTM特征提取器
        self.lstm_extractor = MODELS.build(lstm_extractor)
        
        # 构建分类头
        if head is not None:
            self.head = MODELS.build(head)
        else:
            self.head = None
    
    def extract_feat(self, inputs, data_samples=None):
        """提取多模态特征
        
        Args:
            inputs (torch.Tensor): 图像数据 (batch_size, 3, H, W)
            data_samples (List[DataSample]): 数据样本，包含sequence数据
        
        Returns:
            torch.Tensor: 融合后的特征
        """
        # 提取图像特征
        img_feat = self.backbone(inputs)
        
        if self.neck is not None:
            img_feat = self.neck(img_feat)
        
        # 如果img_feat是tuple，取第一个元素
        if isinstance(img_feat, tuple):
            img_feat = img_feat[0]
        
        # GlobalAveragePooling 的输出可能是 [batch, channels, 1, 1]
        # 需要展平为 [batch, channels]
        if len(img_feat.shape) == 4:
            img_feat = img_feat.squeeze(-1).squeeze(-1)
        
        # 从data_samples中提取时序数据
        sequences = []
        for sample in data_samples:
            # DataSample使用get方法获取字段
            seq = sample.get('sequence')
            if seq is not None:
                if isinstance(seq, np.ndarray):
                    seq = torch.from_numpy(seq)
                sequences.append(seq)
        
        # 将序列数据堆叠成batch并移到正确的设备
        if len(sequences) > 0:
            sequences = torch.stack(sequences).to(inputs.device)
        else:
            raise ValueError("No sequence data found in data_samples")
        
        # 提取时序特征
        seq_feat = self.lstm_extractor(sequences)
        
        # 确保img_feat是2D的 [batch_size, feature_dim]
        if len(img_feat.shape) > 2:
            img_feat = img_feat.view(img_feat.size(0), -1)
        
        # 融合特征：concatenate
        fused_feat = torch.cat([img_feat, seq_feat], dim=1)
        
        return fused_feat
    
    def forward(self, inputs, data_samples=None, mode='tensor'):
        """前向传播
        
        Args:
            inputs (torch.Tensor): 图像数据 (batch_size, 3, H, W)
            data_samples (List[DataSample], optional): 数据样本，包含sequence和label
            mode (str): 模式，'tensor'或'loss'或'predict'
        
        Returns:
            根据mode返回不同的结果
        """
        if mode == 'tensor':
            # 只返回特征
            return self.extract_feat(inputs, data_samples)
        elif mode == 'loss':
            # 训练模式，计算损失
            feats = self.extract_feat(inputs, data_samples)
            # LinearClsHead 期望输入是 tuple
            return self.head.loss((feats,), data_samples)
        elif mode == 'predict':
            # 预测模式
            feats = self.extract_feat(inputs, data_samples)
            # LinearClsHead 期望输入是 tuple
            return self.head.predict((feats,), data_samples)
        else:
            raise RuntimeError(f'Invalid mode "{mode}".')
    
    def loss(self, inputs, data_samples):
        """计算损失
        
        Args:
            inputs (torch.Tensor): 图像数据
            data_samples (List[DataSample]): 数据样本
        
        Returns:
            dict: 损失字典
        """
        feats = self.extract_feat(inputs, data_samples)
        # LinearClsHead 期望输入是 tuple
        return self.head.loss((feats,), data_samples)
    
    def predict(self, inputs, data_samples=None):
        """预测
        
        Args:
            inputs (torch.Tensor): 图像数据
            data_samples (List[DataSample], optional): 数据样本
        
        Returns:
            List[DataSample]: 预测结果
        """
        feats = self.extract_feat(inputs, data_samples)
        # LinearClsHead 期望输入是 tuple
        return self.head.predict((feats,), data_samples)
