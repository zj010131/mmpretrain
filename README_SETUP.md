# MMPretrain 环境配置说明

## 环境信息

- **Python**: 3.8.10
- **PyTorch**: 2.4.1+cu121
- **CUDA**: 12.1 (驱动版本 12.2)
- **GPU**: NVIDIA GeForce RTX 4090
- **MMEngine**: 0.10.7
- **MMCV**: 2.2.0
- **MMPretrain**: 1.2.0

## 已完成的配置

### 1. UV 包管理器
- 位置: `~/.local/bin/uv`
- 版本: 0.9.27

### 2. Python 虚拟环境
- 位置: `.venv/`
- 使用 uv 创建的虚拟环境

### 3. PyPI 镜像源
已配置阿里云镜像源，配置文件位于 `~/.pip/pip.conf`:
```ini
[global]
index-url = https://mirrors.aliyun.com/pypi/simple/
trusted-host = mirrors.aliyun.com

[install]
trusted-host = mirrors.aliyun.com
```

### 4. 已安装的核心包
- PyTorch 2.4.1 (CUDA 12.1 版本)
- torchvision 0.19.1
- torchaudio 2.4.1
- mmengine 0.10.7
- mmcv 2.2.0
- mmpretrain 1.2.0 (开发模式安装)

## 使用方法

### 激活环境
```bash
source .venv/bin/activate
```

### 验证安装
```bash
bash setup_env.sh
```

### 运行训练
```bash
# 激活环境
source .venv/bin/activate

# 单卡训练
python tools/train.py configs/resnet/resnet50_8xb32_in1k.py

# 多卡训练 (例如 4 卡)
bash tools/dist_train.sh configs/resnet/resnet50_8xb32_in1k.py 4
```

### 运行测试
```bash
# 激活环境
source .venv/bin/activate

# 测试模型
python tools/test.py configs/resnet/resnet50_8xb32_in1k.py checkpoints/resnet50_8xb32_in1k.pth
```

### 运行推理
```bash
# 激活环境
source .venv/bin/activate

# 图像分类推理
python demo/image_demo.py demo/demo.JPEG configs/resnet/resnet50_8xb32_in1k.py checkpoints/resnet50_8xb32_in1k.pth
```

## 常用命令

### 使用 uv 安装新包
```bash
# 激活环境后
~/.local/bin/uv pip install <package_name>

# 或者使用普通 pip (会使用阿里云镜像)
pip install <package_name>
```

### 查看已安装的包
```bash
source .venv/bin/activate
pip list
```

### 更新包
```bash
source .venv/bin/activate
pip install --upgrade <package_name>
```

## 脚本说明

### setup_env.sh
环境检查脚本，用于验证所有组件是否正确安装。

使用方法:
```bash
bash setup_env.sh
```

### install_mmpretrain.sh
完整的安装脚本，包含所有安装步骤和备用方案。

使用方法:
```bash
bash install_mmpretrain.sh
```

## 注意事项

1. **虚拟环境**: 每次使用前需要激活虚拟环境
   ```bash
   source .venv/bin/activate
   ```

2. **CUDA 版本**: 当前安装的 PyTorch 使用 CUDA 12.1，与系统 CUDA 12.2 兼容

3. **开发模式**: MMPretrain 以开发模式 (`-e`) 安装，代码修改会立即生效

4. **镜像源**: 已配置阿里云镜像源，加速国内下载

5. **GPU 支持**: 已验证 CUDA 可用，可以使用 GPU 进行训练和推理

## 故障排除

### 如果遇到 CUDA 相关错误
```bash
# 检查 CUDA 是否可用
python -c "import torch; print(torch.cuda.is_available())"

# 检查 GPU 信息
nvidia-smi
```

### 如果遇到包导入错误
```bash
# 确保虚拟环境已激活
source .venv/bin/activate

# 重新安装有问题的包
pip install --force-reinstall <package_name>
```

### 如果需要重新安装
```bash
# 删除虚拟环境
rm -rf .venv

# 运行完整安装脚本
bash install_mmpretrain.sh
```

## 参考资源

- [MMPretrain 官方文档](https://mmpretrain.readthedocs.io/)
- [MMPretrain GitHub](https://github.com/open-mmlab/mmpretrain)
- [OpenMMLab 官网](https://openmmlab.com/)
- [UV 文档](https://github.com/astral-sh/uv)

## 环境配置完成时间

2026-01-27

配置完成！所有组件已成功安装并验证。
