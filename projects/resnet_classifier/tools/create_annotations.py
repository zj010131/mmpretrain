# Copyright (c) OpenMMLab. All rights reserved.
"""
创建多模态数据集标注文件的示例脚本
"""
import json
import os


def create_annotation_file(data_root, output_file, split='train'):
    """创建标注文件
    
    Args:
        data_root (str): 数据根目录
        output_file (str): 输出标注文件路径
        split (str): 数据集划分，'train'或'val'或'test'
    """
    
    # 示例：假设数据组织如下
    # data_root/
    #   ├── images/
    #   │   ├── class0/
    #   │   │   ├── img_001.jpg
    #   │   │   └── ...
    #   │   ├── class1/
    #   │   └── ...
    #   └── sequences/
    #       ├── class0/
    #       │   ├── seq_001.npy  (对应img_001.jpg)
    #       │   └── ...
    #       ├── class1/
    #       └── ...
    
    data_list = []
    
    # 遍历所有类别
    num_classes = 5  # 5个类别
    for class_id in range(num_classes):
        class_name = f'class{class_id}'
        img_dir = os.path.join(data_root, 'images', class_name)
        seq_dir = os.path.join(data_root, 'sequences', class_name)
        
        if not os.path.exists(img_dir):
            print(f"Warning: {img_dir} does not exist, skipping...")
            continue
        
        # 获取该类别下的所有图像
        img_files = sorted([f for f in os.listdir(img_dir) 
                           if f.endswith(('.jpg', '.png', '.jpeg'))])
        
        for img_file in img_files:
            # 构建对应的序列文件名
            base_name = os.path.splitext(img_file)[0]
            seq_file = base_name + '.npy'  # 或 .txt, .csv
            
            img_path = os.path.join('images', class_name, img_file)
            seq_path = os.path.join('sequences', class_name, seq_file)
            
            # 检查序列文件是否存在
            full_seq_path = os.path.join(data_root, seq_path)
            if not os.path.exists(full_seq_path):
                print(f"Warning: {full_seq_path} does not exist, skipping...")
                continue
            
            data_list.append({
                'img_path': img_path,
                'seq_path': seq_path,
                'gt_label': class_id
            })
    
    # 保存标注文件
    annotations = {'data_list': data_list}
    with open(output_file, 'w') as f:
        json.dump(annotations, f, indent=2)
    
    print(f"Created annotation file: {output_file}")
    print(f"Total samples: {len(data_list)}")


def create_example_annotation():
    """创建示例标注文件（用于测试）"""
    
    # 示例数据
    data_list = [
        {
            'img_path': 'images/class0/sample_001.jpg',
            'seq_path': 'sequences/class0/sample_001.npy',
            'gt_label': 0
        },
        {
            'img_path': 'images/class0/sample_002.jpg',
            'seq_path': 'sequences/class0/sample_002.npy',
            'gt_label': 0
        },
        {
            'img_path': 'images/class1/sample_003.jpg',
            'seq_path': 'sequences/class1/sample_003.npy',
            'gt_label': 1
        },
        # ... 更多样本
    ]
    
    annotations = {'data_list': data_list}
    
    # 保存示例标注文件
    with open('example_annotations.json', 'w') as f:
        json.dump(annotations, f, indent=2)
    
    print("Created example annotation file: example_annotations.json")


if __name__ == '__main__':
    # 创建示例标注文件
    create_example_annotation()
    
    # 如果你有实际的数据，可以使用以下代码
    # data_root = 'data/multimodal'
    # create_annotation_file(data_root, 'train_annotations.json', 'train')
    # create_annotation_file(data_root, 'val_annotations.json', 'val')
