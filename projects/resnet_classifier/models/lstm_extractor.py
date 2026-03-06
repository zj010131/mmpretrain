# Copyright (c) OpenMMLab. All rights reserved.
"""
LSTM时序特征提取器
用于处理时序信号数据（如加速度数据）
"""
import torch
import torch.nn as nn
from mmengine.model import BaseModule
from mmpretrain.registry import MODELS


@MODELS.register_module()
class LSTMFeatureExtractor(BaseModule):
    """LSTM时序特征提取器
    
    用于提取时序信号的特征，例如加速度数据。
    
    Args:
        input_dim (int): 输入特征维度（例如2表示垂向和前向加速度）
        hidden_dim (int): LSTM隐藏层维度
        num_layers (int): LSTM层数
        bidirectional (bool): 是否使用双向LSTM
        dropout (float): dropout比率
        output_dim (int): 输出特征维度，如果为None则使用hidden_dim
    """
    
    def __init__(self,
                 input_dim=2,
                 hidden_dim=128,
                 num_layers=2,
                 bidirectional=True,
                 dropout=0.3,
                 output_dim=None,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.dropout = dropout
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # 计算LSTM输出维度
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
        # 可选的输出投影层
        if output_dim is not None:
            self.output_proj = nn.Sequential(
                nn.Linear(lstm_output_dim, output_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            )
            self.out_channels = output_dim
        else:
            self.output_proj = None
            self.out_channels = lstm_output_dim
    
    def forward(self, x):
        """前向传播
        
        Args:
            x (torch.Tensor): 输入时序数据，形状为(batch_size, seq_len, input_dim)
        
        Returns:
            torch.Tensor: 提取的特征，形状为(batch_size, out_channels)
        """
        # LSTM前向传播
        # lstm_out: (batch_size, seq_len, hidden_dim * num_directions)
        # h_n: (num_layers * num_directions, batch_size, hidden_dim)
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # 使用最后一个时间步的输出
        # 如果是双向LSTM，需要拼接前向和后向的最后一层隐藏状态
        if self.bidirectional:
            # 取最后一层的前向和后向隐藏状态
            forward_hidden = h_n[-2, :, :]  # (batch_size, hidden_dim)
            backward_hidden = h_n[-1, :, :]  # (batch_size, hidden_dim)
            hidden = torch.cat([forward_hidden, backward_hidden], dim=1)
        else:
            hidden = h_n[-1, :, :]  # (batch_size, hidden_dim)
        
        # 可选的输出投影
        if self.output_proj is not None:
            hidden = self.output_proj(hidden)
        
        return hidden
