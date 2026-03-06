# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
import torch
from mmcv.transforms import BaseTransform
from mmpretrain.registry import TRANSFORMS
from mmpretrain.structures import DataSample


@TRANSFORMS.register_module()
class PackMultiModalInputs(BaseTransform):
    """打包多模态输入数据
    
    将图像数据转换为tensor，并将元数据（包括sequence）打包到DataSample中。
    
    Args:
        meta_keys (Sequence[str]): 需要保存到DataSample中的元数据键。
    """
    
    def __init__(self, meta_keys=('img_path', 'ori_shape', 'img_shape',
                                  'scale_factor', 'flip', 'flip_direction',
                                  'gt_label', 'sequence')):
        self.meta_keys = meta_keys

    def transform(self, results: dict) -> dict:
        """转换函数
        
        Args:
            results (dict): 结果字典
            
        Returns:
            dict: 包含'inputs'和'data_samples'的字典
        """
        packed_results = dict()
        if 'img' in results:
            img = results['img']
            if len(img.shape) < 3:
                img = np.expand_dims(img, -1)
            if not img.flags.c_contiguous:
                img = np.ascontiguousarray(img.transpose(2, 0, 1))
                img = torch.from_numpy(img).to(torch.float32)
            else:
                img = torch.from_numpy(img.transpose(2, 0, 1)).to(torch.float32)
            packed_results['inputs'] = img

        data_sample = DataSample()
        
        # 处理sequence数据
        if 'sequence' in results:
            sequence = results['sequence']
            if isinstance(sequence, np.ndarray):
                sequence = torch.from_numpy(sequence).to(torch.float32)
            elif isinstance(sequence, list):
                sequence = torch.tensor(sequence, dtype=torch.float32)
            
            # 将sequence保存到data_sample中
            # 注意：DataSample是一个动态结构，可以直接赋值
            data_sample.set_field(sequence, 'sequence')

        # 处理其他元数据
        for key in self.meta_keys:
            if key in results:
                if key == 'gt_label':
                    data_sample.set_gt_label(results[key])
                elif key != 'sequence':  # sequence已经处理过了
                    data_sample.set_metainfo({key: results[key]})

        packed_results['data_samples'] = data_sample
        return packed_results
