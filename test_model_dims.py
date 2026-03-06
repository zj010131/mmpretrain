#!/usr/bin/env python
"""测试模型各层的输出维度"""
import torch
import sys
sys.path.insert(0, '.')

from mmpretrain.registry import MODELS
from projects.resnet_classifier.models import *

# 创建模型组件
print("=" * 60)
print("测试模型各层维度")
print("=" * 60)

# 1. 测试 ResNet backbone
print("\n1. 测试 ResNet50 backbone:")
backbone_cfg = dict(
    type='ResNet',
    depth=50,
    num_stages=4,
    out_indices=(3,),
    style='pytorch'
)
backbone = MODELS.build(backbone_cfg)
backbone.eval()

dummy_img = torch.randn(16, 3, 224, 224)
with torch.no_grad():
    backbone_out = backbone(dummy_img)
    
if isinstance(backbone_out, tuple):
    print(f"   Backbone输出 (tuple): {[x.shape for x in backbone_out]}")
    backbone_feat = backbone_out[0]
else:
    print(f"   Backbone输出: {backbone_out.shape}")
    backbone_feat = backbone_out

# 2. 测试 GlobalAveragePooling
print("\n2. 测试 GlobalAveragePooling:")
neck_cfg = dict(type='GlobalAveragePooling')
neck = MODELS.build(neck_cfg)

with torch.no_grad():
    neck_out = neck(backbone_out)
    
if isinstance(neck_out, tuple):
    print(f"   Neck输出 (tuple): {[x.shape for x in neck_out]}")
    neck_feat = neck_out[0]
else:
    print(f"   Neck输出: {neck_out.shape}")
    neck_feat = neck_out

# 3. 测试 LSTM
print("\n3. 测试 LSTM特征提取器:")
lstm_cfg = dict(
    type='LSTMFeatureExtractor',
    input_dim=2,
    hidden_dim=128,
    num_layers=2,
    bidirectional=True,
    dropout=0.3,
    output_dim=256
)
lstm = MODELS.build(lstm_cfg)
lstm.eval()

dummy_seq = torch.randn(16, 100, 2)
with torch.no_grad():
    lstm_out = lstm(dummy_seq)
print(f"   LSTM输出: {lstm_out.shape}")

# 4. 测试特征融合
print("\n4. 测试特征融合:")
# 确保neck_feat是2D的
if len(neck_feat.shape) == 4:
    neck_feat_2d = neck_feat.squeeze(-1).squeeze(-1)
    print(f"   Neck特征 squeeze后: {neck_feat_2d.shape}")
elif len(neck_feat.shape) > 2:
    neck_feat_2d = neck_feat.view(neck_feat.size(0), -1)
    print(f"   Neck特征 flatten后: {neck_feat_2d.shape}")
else:
    neck_feat_2d = neck_feat
    print(f"   Neck特征: {neck_feat_2d.shape}")

fused_feat = torch.cat([neck_feat_2d, lstm_out], dim=1)
print(f"   融合后特征: {fused_feat.shape}")
print(f"   期望的 in_channels: {fused_feat.shape[1]}")

# 5. 测试分类头
print("\n5. 测试分类头:")
head_cfg = dict(
    type='LinearClsHead',
    num_classes=5,
    in_channels=fused_feat.shape[1],  # 使用实际的维度
    loss=dict(type='CrossEntropyLoss', loss_weight=1.0),
    topk=(1,),
)
head = MODELS.build(head_cfg)
head.eval()

print(f"   分类头的 fc 层: {head.fc}")
print(f"   fc.weight shape: {head.fc.weight.shape}")
print(f"   fc.bias shape: {head.fc.bias.shape}")

with torch.no_grad():
    # 直接调用 fc 层
    fc_out = head.fc(fused_feat)
    print(f"   fc 层输出: {fc_out.shape}")
    
    # 调用整个 head
    head_out = head(fused_feat)
    
if isinstance(head_out, tuple):
    print(f"   分类头输出 (tuple): {[x.shape if hasattr(x, 'shape') else type(x) for x in head_out]}")
    if len(head_out) > 0:
        print(f"   第一个元素: {head_out[0].shape if hasattr(head_out[0], 'shape') else head_out[0]}")
else:
    print(f"   分类头输出: {head_out.shape if hasattr(head_out, 'shape') else type(head_out)}")

print("\n" + "=" * 60)
print("结论:")
print(f"   配置文件中应该设置: in_channels={fused_feat.shape[1]}")
print("=" * 60)
