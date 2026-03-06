# Copyright (c) OpenMMLab. All rights reserved.
"""
图像和时序数据同步工具
用于从连续的加速度数据中提取与图像对应的时序片段
"""
import numpy as np
import os
import json
from typing import Literal, List, Tuple
import argparse


class TimeSeriesImageSynchronizer:
    """时序数据与图像同步器
    
    用于处理连续采集的加速度数据和离散的图像数据之间的同步问题。
    
    Args:
        sampling_rate (float): 加速度数据的采样率（Hz）
        window_size (float): 时间窗口大小（秒）
        mode (str): 同步模式
            - 'center': 以图像时刻为中心，前后各取一半
            - 'before': 只取图像之前的数据（推荐用于分类）
            - 'after': 只取图像之后的数据
    """
    
    def __init__(self,
                 sampling_rate: float = 100.0,
                 window_size: float = 1.0,
                 mode: Literal['center', 'before', 'after'] = 'before'):
        self.sampling_rate = sampling_rate
        self.window_size = window_size
        self.mode = mode
        self.num_samples = int(window_size * sampling_rate)
        
        print(f"初始化同步器:")
        print(f"  采样率: {sampling_rate} Hz")
        print(f"  时间窗口: {window_size} 秒")
        print(f"  模式: {mode}")
        print(f"  每个样本点数: {self.num_samples}")
    
    def extract_sequence(self,
                        acceleration_data: np.ndarray,
                        image_timestamp: float) -> np.ndarray:
        """为指定时间戳的图像提取对应的时序数据
        
        Args:
            acceleration_data (np.ndarray): 完整的加速度数据，形状为(N, 2)
            image_timestamp (float): 图像时间戳（秒）
        
        Returns:
            np.ndarray: 提取的时序片段，形状为(num_samples, 2)
        """
        # 计算图像对应的索引
        image_idx = int(image_timestamp * self.sampling_rate)
        
        # 根据模式确定起止索引
        if self.mode == 'center':
            # 以图像时刻为中心，前后各取一半
            start_idx = image_idx - self.num_samples // 2
            end_idx = image_idx + self.num_samples // 2
        elif self.mode == 'before':
            # 只取图像之前的数据（推荐用于分类）
            start_idx = image_idx - self.num_samples
            end_idx = image_idx
        elif self.mode == 'after':
            # 只取图像之后的数据
            start_idx = image_idx
            end_idx = image_idx + self.num_samples
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        
        # 边界处理
        original_start = start_idx
        original_end = end_idx
        start_idx = max(0, start_idx)
        end_idx = min(len(acceleration_data), end_idx)
        
        # 提取数据
        sequence = acceleration_data[start_idx:end_idx].copy()
        
        # 长度处理
        if len(sequence) < self.num_samples:
            # 如果数据不够，使用边缘值填充
            pad_length = self.num_samples - len(sequence)
            if original_start < 0:
                # 开头不够，前面填充
                sequence = np.pad(sequence, ((pad_length, 0), (0, 0)), mode='edge')
            else:
                # 结尾不够，后面填充
                sequence = np.pad(sequence, ((0, pad_length), (0, 0)), mode='edge')
        elif len(sequence) > self.num_samples:
            # 如果数据太多，截断
            sequence = sequence[:self.num_samples]
        
        return sequence.astype(np.float32)
    
    def process_dataset(self,
                       acceleration_file: str,
                       image_timestamps: List[float],
                       image_paths: List[str],
                       labels: List[int],
                       output_dir: str,
                       split_name: str = 'train') -> str:
        """批量处理数据集
        
        Args:
            acceleration_file (str): 完整加速度数据文件路径(.npy或.txt)
            image_timestamps (list): 图像时间戳列表（秒）
            image_paths (list): 图像路径列表（相对路径）
            labels (list): 标签列表
            output_dir (str): 输出目录
            split_name (str): 数据集划分名称（train/val/test）
        
        Returns:
            str: 标注文件路径
        """
        # 加载完整的加速度数据
        print(f"\n加载加速度数据: {acceleration_file}")
        if acceleration_file.endswith('.npy'):
            acc_data = np.load(acceleration_file)
        elif acceleration_file.endswith('.txt') or acceleration_file.endswith('.csv'):
            acc_data = np.loadtxt(acceleration_file, delimiter=',')
        else:
            raise ValueError(f"不支持的文件格式: {acceleration_file}")
        
        print(f"  数据形状: {acc_data.shape}")
        print(f"  数据时长: {len(acc_data) / self.sampling_rate:.2f} 秒")
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        seq_dir = os.path.join(output_dir, 'sequences')
        os.makedirs(seq_dir, exist_ok=True)
        
        # 处理每张图像
        data_list = []
        skipped = 0
        
        print(f"\n开始处理 {len(image_timestamps)} 个样本...")
        for i, (timestamp, img_path, label) in enumerate(
            zip(image_timestamps, image_paths, labels)):
            
            try:
                # 提取对应的时序数据
                sequence = self.extract_sequence(acc_data, timestamp)
                
                # 保存时序数据
                seq_filename = f'{split_name}_seq_{i:04d}.npy'
                seq_path = os.path.join(seq_dir, seq_filename)
                np.save(seq_path, sequence)
                
                # 记录数据信息
                data_list.append({
                    'img_path': img_path,
                    'seq_path': os.path.join('sequences', seq_filename),
                    'gt_label': int(label),
                    'timestamp': float(timestamp)
                })
                
                if (i + 1) % 100 == 0:
                    print(f"  已处理 {i + 1}/{len(image_timestamps)} 个样本")
                    
            except Exception as e:
                print(f"  警告: 处理样本 {i} 时出错: {e}")
                skipped += 1
                continue
        
        # 保存标注文件
        ann_file = os.path.join(output_dir, f'{split_name}_annotations.json')
        with open(ann_file, 'w') as f:
            json.dump({'data_list': data_list}, f, indent=2)
        
        print(f"\n处理完成！")
        print(f"  成功: {len(data_list)} 个样本")
        print(f"  跳过: {skipped} 个样本")
        print(f"  时序数据保存在: {seq_dir}")
        print(f"  标注文件: {ann_file}")
        
        return ann_file


def parse_timestamp_file(timestamp_file: str) -> Tuple[List[float], List[str], List[int]]:
    """解析时间戳文件
    
    文件格式（CSV）:
    image_path,timestamp,label
    images/class0/img_001.jpg,1.0,0
    images/class0/img_002.jpg,2.0,0
    
    Args:
        timestamp_file (str): 时间戳文件路径
    
    Returns:
        tuple: (timestamps, image_paths, labels)
    """
    timestamps = []
    image_paths = []
    labels = []
    
    with open(timestamp_file, 'r') as f:
        # 跳过表头
        header = f.readline()
        
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split(',')
            if len(parts) >= 3:
                img_path = parts[0]
                timestamp = float(parts[1])
                label = int(parts[2])
                
                image_paths.append(img_path)
                timestamps.append(timestamp)
                labels.append(label)
    
    return timestamps, image_paths, labels


def main():
    parser = argparse.ArgumentParser(
        description='同步图像和时序数据')
    
    parser.add_argument('--acceleration-file', type=str, required=True,
                       help='完整的加速度数据文件(.npy或.txt)')
    parser.add_argument('--timestamp-file', type=str, required=True,
                       help='时间戳文件(CSV格式: image_path,timestamp,label)')
    parser.add_argument('--output-dir', type=str, required=True,
                       help='输出目录')
    parser.add_argument('--sampling-rate', type=float, default=100.0,
                       help='采样率(Hz), 默认100')
    parser.add_argument('--window-size', type=float, default=1.0,
                       help='时间窗口大小(秒), 默认1.0')
    parser.add_argument('--mode', type=str, default='before',
                       choices=['center', 'before', 'after'],
                       help='同步模式, 默认before')
    parser.add_argument('--split-name', type=str, default='train',
                       help='数据集划分名称, 默认train')
    
    args = parser.parse_args()
    
    # 创建同步器
    synchronizer = TimeSeriesImageSynchronizer(
        sampling_rate=args.sampling_rate,
        window_size=args.window_size,
        mode=args.mode
    )
    
    # 解析时间戳文件
    print(f"\n解析时间戳文件: {args.timestamp_file}")
    timestamps, image_paths, labels = parse_timestamp_file(args.timestamp_file)
    print(f"  找到 {len(timestamps)} 个样本")
    
    # 处理数据集
    ann_file = synchronizer.process_dataset(
        acceleration_file=args.acceleration_file,
        image_timestamps=timestamps,
        image_paths=image_paths,
        labels=labels,
        output_dir=args.output_dir,
        split_name=args.split_name
    )
    
    print(f"\n全部完成！标注文件: {ann_file}")


def example_usage():
    """使用示例"""
    print("=" * 70)
    print("图像-时序数据同步工具 - 使用示例")
    print("=" * 70)
    
    # 创建示例数据
    print("\n1. 创建示例数据...")
    os.makedirs('example_sync_data', exist_ok=True)
    
    # 生成10秒的连续加速度数据（100Hz）
    time_points = np.linspace(0, 10, 1000)
    acc_vertical = np.sin(2 * np.pi * time_points) + np.random.normal(0, 0.1, 1000)
    acc_forward = np.cos(2 * np.pi * time_points) + np.random.normal(0, 0.1, 1000)
    full_acceleration = np.stack([acc_vertical, acc_forward], axis=1)
    
    acc_file = 'example_sync_data/full_acceleration.npy'
    np.save(acc_file, full_acceleration)
    print(f"   保存加速度数据: {acc_file}, 形状: {full_acceleration.shape}")
    
    # 创建时间戳文件
    timestamp_file = 'example_sync_data/timestamps.csv'
    with open(timestamp_file, 'w') as f:
        f.write('image_path,timestamp,label\n')
        for i in range(5):
            timestamp = 2.0 + i * 1.5  # 从2秒开始，每1.5秒一张图
            label = i % 3  # 3个类别
            f.write(f'images/class{label}/img_{i:03d}.jpg,{timestamp},{label}\n')
    
    print(f"   创建时间戳文件: {timestamp_file}")
    
    # 创建同步器并处理
    print("\n2. 同步数据...")
    synchronizer = TimeSeriesImageSynchronizer(
        sampling_rate=100.0,
        window_size=1.0,
        mode='before'
    )
    
    timestamps, image_paths, labels = parse_timestamp_file(timestamp_file)
    
    ann_file = synchronizer.process_dataset(
        acceleration_file=acc_file,
        image_timestamps=timestamps,
        image_paths=image_paths,
        labels=labels,
        output_dir='example_sync_data/processed',
        split_name='example'
    )
    
    # 验证结果
    print("\n3. 验证结果...")
    with open(ann_file, 'r') as f:
        annotations = json.load(f)
    
    print(f"   标注文件包含 {len(annotations['data_list'])} 个样本")
    print(f"   第一个样本:")
    first_sample = annotations['data_list'][0]
    print(f"     图像: {first_sample['img_path']}")
    print(f"     时序: {first_sample['seq_path']}")
    print(f"     标签: {first_sample['gt_label']}")
    print(f"     时间戳: {first_sample['timestamp']}秒")
    
    # 加载并检查时序数据
    seq_path = os.path.join('example_sync_data/processed', first_sample['seq_path'])
    sequence = np.load(seq_path)
    print(f"     时序数据形状: {sequence.shape}")
    
    print("\n" + "=" * 70)
    print("示例完成！查看 example_sync_data/processed/ 目录")
    print("=" * 70)


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) == 1:
        # 没有参数，运行示例
        example_usage()
    else:
        # 有参数，运行主程序
        main()
