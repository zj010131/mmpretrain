# Copyright (c) OpenMMLab. All rights reserved.
"""
自定义ResNet分类网络
基于MMPreTrain的ResNet实现，可以根据需要进行扩展和修改
"""
from mmpretrain.models import ResNet
from mmpretrain.registry import MODELS


@MODELS.register_module()
class MyResNet(ResNet):
    """自定义ResNet分类网络
    
    这是一个基于MMPreTrain ResNet的自定义实现。
    你可以在这里添加自己的修改，例如：
    - 修改网络结构
    - 添加新的层
    - 实现特殊的前向传播逻辑
    - 添加额外的输出
    
    Args:
        depth (int): ResNet的深度，可选值为18, 34, 50, 101, 152
        num_stages (int): ResNet的stage数量，默认为4
        strides (Sequence[int]): 每个stage的步长
        dilations (Sequence[int]): 每个stage的膨胀率
        out_indices (Sequence[int]): 输出特征图的索引
        style (str): ResNet的风格，'pytorch'或'caffe'
        deep_stem (bool): 是否使用深度stem
        avg_down (bool): 是否使用avg pool进行下采样
        frozen_stages (int): 冻结的stage数量
        conv_cfg (dict): 卷积层配置
        norm_cfg (dict): 归一化层配置
        norm_eval (bool): 是否在eval模式下冻结BN
        with_cp (bool): 是否使用checkpoint来节省内存
        zero_init_residual (bool): 是否对残差块的最后一个BN进行零初始化
    """

    def __init__(self, **kwargs):
        """初始化MyResNet
        
        Args:
            **kwargs: ResNet的所有参数
        """
        print('=' * 60)
        print('初始化自定义ResNet分类网络')
        print(f'网络深度: {kwargs.get("depth", "未指定")}')
        print(f'输出索引: {kwargs.get("out_indices", "未指定")}')
        print('=' * 60)
        
        super().__init__(**kwargs)

    def forward(self, x):
        """前向传播
        
        Args:
            x (torch.Tensor): 输入图像张量，形状为(batch_size, channels, height, width)
        
        Returns:
            tuple[torch.Tensor]: 输出特征图的元组
        """
        # 调用父类的forward方法
        # 如果需要自定义前向传播逻辑，可以在这里修改
        return super().forward(x)
    
    def train(self, mode=True):
        """设置训练模式
        
        Args:
            mode (bool): 是否为训练模式
        """
        super().train(mode)
        # 可以在这里添加自定义的训练模式设置
        return self
