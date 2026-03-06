# Copyright (c) OpenMMLab. All rights reserved.
"""
生成示例多模态数据的脚本
用于测试多模态分类器
"""
import numpy as np
import os
from PIL import Image


def generate_sample_data(output_dir='data/multimodal', num_samples_per_class=10):
    """生成示例数据用于测试
    
    Args:
        output_dir (str): 输出目录
        num_samples_per_class (int): 每个类别的样本数
    """
    
    num_classes = 5
    seq_length = 100
    
    # 创建目录结构
    for class_id in range(num_classes):
        os.makedirs(os.path.join(output_dir, 'images', f'class{class_id}'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'sequences', f'class{class_id}'), exist_ok=True)
    
    print(f"生成示例数据到: {output_dir}")
    
    for class_id in range(num_classes):
        print(f"生成类别 {class_id} 的数据...")
        
        for sample_id in range(num_samples_per_class):
            sample_name = f'sample_{class_id:02d}_{sample_id:03d}'
            
            # 1. 生成示例图像（随机彩色图像）
            img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            img_pil = Image.fromarray(img)
            img_path = os.path.join(output_dir, 'images', f'class{class_id}', f'{sample_name}.jpg')
            img_pil.save(img_path)
            
            # 2. 生成示例时序数据（模拟加速度数据）
            # 为不同类别生成不同模式的时序数据
            t = np.linspace(0, 4*np.pi, seq_length)
            
            if class_id == 0:
                # 类别0: 正弦波
                vertical = np.sin(t) + np.random.normal(0, 0.1, seq_length)
                forward = np.cos(t) + np.random.normal(0, 0.1, seq_length)
            elif class_id == 1:
                # 类别1: 高频振荡
                vertical = np.sin(3*t) + np.random.normal(0, 0.1, seq_length)
                forward = np.cos(3*t) + np.random.normal(0, 0.1, seq_length)
            elif class_id == 2:
                # 类别2: 低频振荡
                vertical = np.sin(0.5*t) + np.random.normal(0, 0.1, seq_length)
                forward = np.cos(0.5*t) + np.random.normal(0, 0.1, seq_length)
            elif class_id == 3:
                # 类别3: 递增趋势
                vertical = t/10 + np.random.normal(0, 0.1, seq_length)
                forward = -t/10 + np.random.normal(0, 0.1, seq_length)
            else:
                # 类别4: 随机噪声
                vertical = np.random.normal(0, 1, seq_length)
                forward = np.random.normal(0, 1, seq_length)
            
            # 组合为 (seq_length, 2) 的数组
            sequence = np.stack([vertical, forward], axis=1).astype(np.float32)
            
            # 保存为.npy文件
            seq_path = os.path.join(output_dir, 'sequences', f'class{class_id}', f'{sample_name}.npy')
            np.save(seq_path, sequence)
    
    print(f"完成！共生成 {num_classes * num_samples_per_class} 个样本")
    print(f"图像保存在: {output_dir}/images/")
    print(f"时序数据保存在: {output_dir}/sequences/")


def create_train_val_split(data_root='data/multimodal', train_ratio=0.8):
    """创建训练集和验证集的标注文件
    
    Args:
        data_root (str): 数据根目录
        train_ratio (float): 训练集比例
    """
    import json
    import random
    
    all_samples = []
    num_classes = 5
    
    # 收集所有样本
    for class_id in range(num_classes):
        img_dir = os.path.join(data_root, 'images', f'class{class_id}')
        if not os.path.exists(img_dir):
            continue
        
        img_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.jpg')])
        
        for img_file in img_files:
            base_name = os.path.splitext(img_file)[0]
            seq_file = base_name + '.npy'
            
            all_samples.append({
                'img_path': os.path.join('images', f'class{class_id}', img_file),
                'seq_path': os.path.join('sequences', f'class{class_id}', seq_file),
                'gt_label': class_id
            })
    
    # 随机打乱
    random.shuffle(all_samples)
    
    # 划分训练集和验证集
    split_idx = int(len(all_samples) * train_ratio)
    train_samples = all_samples[:split_idx]
    val_samples = all_samples[split_idx:]
    
    # 保存标注文件
    train_ann = {'data_list': train_samples}
    val_ann = {'data_list': val_samples}
    
    train_file = os.path.join(data_root, 'train_annotations.json')
    val_file = os.path.join(data_root, 'val_annotations.json')
    
    with open(train_file, 'w') as f:
        json.dump(train_ann, f, indent=2)
    
    with open(val_file, 'w') as f:
        json.dump(val_ann, f, indent=2)
    
    print(f"\n创建标注文件:")
    print(f"训练集: {train_file} ({len(train_samples)} 样本)")
    print(f"验证集: {val_file} ({len(val_samples)} 样本)")


if __name__ == '__main__':
    # 生成示例数据
    output_dir = 'data/multimodal'
    generate_sample_data(output_dir, num_samples_per_class=20)
    
    # 创建训练/验证集划分
    create_train_val_split(output_dir, train_ratio=0.8)
    
    print("\n数据准备完成！")
    print("现在可以运行训练命令:")
    print("mim train mmpretrain projects/resnet_classifier/configs/multimodal_resnet50_lstm.py")
