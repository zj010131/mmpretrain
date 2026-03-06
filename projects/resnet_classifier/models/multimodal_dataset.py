# Copyright (c) OpenMMLab. All rights reserved.
"""
多模态数据集 - 同时加载图像和时序数据
"""
import os
import numpy as np
import torch
from mmengine.fileio import load
from mmpretrain.datasets import BaseDataset
from mmpretrain.registry import DATASETS


@DATASETS.register_module()
class MultiModalDataset(BaseDataset):
    """多模态数据集
    
    同时加载图像数据和时序数据（如加速度数据）。
    
    数据格式要求：
    - 图像文件：标准图像格式（jpg, png等）
    - 时序数据：numpy文件(.npy)或文本文件(.txt, .csv)
    
    标注文件格式（JSON或文本）：
    {
        "data_list": [
            {
                "img_path": "path/to/image1.jpg",
                "seq_path": "path/to/sequence1.npy",
                "gt_label": 0
            },
            ...
        ]
    }
    
    Args:
        ann_file (str): 标注文件路径
        data_root (str): 数据根目录
        seq_length (int): 时序数据的长度，如果实际长度不足会padding
        pipeline (list): 数据处理pipeline
    """
    
    def __init__(self,
                 ann_file='',
                 data_root='',
                 seq_length=100,
                 **kwargs):
        self.seq_length = seq_length
        super().__init__(
            ann_file=ann_file,
            data_root=data_root,
            **kwargs)
    
    def load_data_list(self):
        """加载数据列表
        
        Returns:
            list: 数据信息列表
        """
        # 加载标注文件
        annotations = load(self.ann_file)
        
        data_list = []
        for item in annotations.get('data_list', annotations):
            data_info = {
                'img_path': os.path.join(self.data_root, item['img_path']),
                'seq_path': os.path.join(self.data_root, item['seq_path']),
                'gt_label': item['gt_label']
            }
            data_list.append(data_info)
        
        return data_list
    
    def get_data_info(self, idx):
        """获取指定索引的数据信息
        
        Args:
            idx (int): 数据索引
        
        Returns:
            dict: 数据信息
        """
        data_info = super().get_data_info(idx)
        
        # 加载时序数据
        seq_path = data_info['seq_path']
        if seq_path.endswith('.npy'):
            sequence = np.load(seq_path)
        elif seq_path.endswith('.txt') or seq_path.endswith('.csv'):
            sequence = np.loadtxt(seq_path, delimiter=',')
        else:
            raise ValueError(f"Unsupported sequence file format: {seq_path}")
        
        # 处理序列长度
        if len(sequence) > self.seq_length:
            # 如果太长，截断
            sequence = sequence[:self.seq_length]
        elif len(sequence) < self.seq_length:
            # 如果太短，padding
            pad_length = self.seq_length - len(sequence)
            sequence = np.pad(sequence, ((0, pad_length), (0, 0)), mode='constant')
        
        # 转换为float32
        sequence = sequence.astype(np.float32)
        
        # 添加到data_info
        data_info['sequence'] = sequence
        
        return data_info
    
    def __getitem__(self, idx):
        """获取数据项
        
        Args:
            idx (int): 数据索引
        
        Returns:
            dict: 处理后的数据
        """
        data_info = self.get_data_info(idx)
        
        # 应用pipeline处理图像
        data_info = self.pipeline(data_info)
        
        return data_info
