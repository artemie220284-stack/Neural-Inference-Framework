#!/usr/bin/env python3
"""
CNN模型训练脚本
训练一个简单的CNN模型用于MNIST分类
"""

import os
import numpy as np
import struct
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from download_mnist import verify_mnist_files

def load_mnist_pytorch(images_path, labels_path, max_samples=None):
    """为PyTorch加载MNIST数据集"""
    with open(images_path, 'rb') as f:
        magic, num, rows, cols = struct.unpack('>IIII', f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 1, rows, cols)
    
    with open(labels_path, 'rb') as f:
        magic, num = struct.unpack('>II', f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    
    if max_samples:
        images = images[:max_samples]
        labels = labels[:max_samples]
    
    # 归一化到 [0, 1]
    images = images.astype(np.float32) / 255.0
    
    # 转换为PyTorch张量
    images_tensor = torch.from_numpy(images)
    labels_tensor = torch.from_numpy(labels).long()
    
    return images_tensor, labels_tensor

class SimpleCNN(nn.Module):
    """简单的CNN模型"""
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 卷积层部分
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)  # 28x28 -> 28x28
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)      # 28x28 -> 14x14
        
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1) # 14x14 -> 14x14
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)      # 14x14 -> 7x7
        
        # 全连接层部分
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(16 * 7 * 7, 64)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(64, 10)
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu3(x)
        x = self.fc2(x)
        x = self.softmax(x)
        
        return x

def train_cnn_model():
    """训练CNN模型"""
    print("训练简单CNN模型...")
    
    # 检查是否有GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载数据
    print("加载MNIST数据...")
    train_images, train_labels = load_mnist_pytorch('data/train-images-idx3-ubyte',
                                                   'data/train-labels-idx1-ubyte',
                                                   max_samples=5000)
    
    test_images, test_labels = load_mnist_pytorch('data/t10k-images-idx3-ubyte',
                                                 'data/t10k-labels-idx1-ubyte',
                                                 max_samples=1000)
    
    # 创建数据加载器
    train_dataset = TensorDataset(train_images, train_labels)
    test_dataset = TensorDataset(test_images, test_labels)
    
    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"训练集: {len(train_dataset)} 个样本")
    print(f"测试集: {len(test_dataset)} 个样本")
    
    # 创建模型
    model = SimpleCNN().to(device)
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 训练参数
    epochs = 5
    
    print("\n开始训练...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            
            # 前向传播
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # 统计
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            if (batch_idx + 1) % 50 == 0:
                print(f"  Batch {batch_idx+1}/{len(train_loader)}, "
                      f"Loss: {loss.item():.4f}")
        
        # 计算训练准确率
        train_acc = 100. * correct / total
        
        # 在测试集上评估
        model.eval()
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                test_total += targets.size(0)
                test_correct += predicted.eq(targets).sum().item()
        
        test_acc = 100. * test_correct / test_total
        
        print(f"Epoch {epoch+1}/{epochs}: "
              f"Loss: {running_loss/len(train_loader):.4f}, "
              f"Train Acc: {train_acc:.2f}%, "
              f"Test Acc: {test_acc:.2f}%")
    
    print("\n训练完成！")
    return model

def extract_model_weights(model):
    """从PyTorch模型中提取权重"""
    weights = {}
    
    # 提取Conv2D层权重
    # conv1: 1输入通道, 8输出通道, 3x3核
    conv1_weight = model.conv1.weight.detach().cpu().numpy()  # (8, 1, 3, 3)
    conv1_bias = model.conv1.bias.detach().cpu().numpy()      # (8,)
    
    # conv2: 8输入通道, 16输出通道, 3x3核
    conv2_weight = model.conv2.weight.detach().cpu().numpy()  # (16, 8, 3, 3)
    conv2_bias = model.conv2.bias.detach().cpu().numpy()      # (16,)
    
    # 全连接层权重
    fc1_weight = model.fc1.weight.detach().cpu().numpy()      # (64, 784)
    fc1_bias = model.fc1.bias.detach().cpu().numpy()          # (64,)
    
    fc2_weight = model.fc2.weight.detach().cpu().numpy()      # (10, 64)
    fc2_bias = model.fc2.bias.detach().cpu().numpy()          # (10,)
    
    weights['conv1'] = {
        'weight': conv1_weight.astype(np.float32),
        'bias': conv1_bias.astype(np.float32),
        'in_channels': 1,
        'out_channels': 8,
        'kernel_size': 3
    }
    
    weights['conv2'] = {
        'weight': conv2_weight.astype(np.float32),
        'bias': conv2_bias.astype(np.float32),
        'in_channels': 8,
        'out_channels': 16,
        'kernel_size': 3
    }
    
    weights['fc1'] = {
        'weight': fc1_weight.astype(np.float32),
        'bias': fc1_bias.astype(np.float32),
        'in_features': 784,
        'out_features': 64
    }
    
    weights['fc2'] = {
        'weight': fc2_weight.astype(np.float32),
        'bias': fc2_bias.astype(np.float32),
        'in_features': 64,
        'out_features': 10
    }
    
    return weights

def save_cnn_model_weights(weights, filename):
    """保存CNN模型权重到二进制文件"""
    print(f"\n保存CNN模型权重到: {filename}")
    
    with open(filename, 'wb') as f:
        # 写入魔数
        f.write(struct.pack('I', 0x4E455552))  # 'NEUR'
        
        # 第一层: Conv2D
        f.write(struct.pack('I', 1))  # 层类型: Conv2D
        
        conv1 = weights['conv1']
        param_size = (4 + 4 + 4 + 4 + 4 + 4 + 1 +  # 参数头
                     conv1['weight'].size * 4 +    # 权重数据
                     conv1['bias'].size * 4)       # 偏置数据
        
        f.write(struct.pack('I', param_size))
        
        # 写入Conv2D参数
        f.write(struct.pack('I', conv1['in_channels']))
        f.write(struct.pack('I', conv1['out_channels']))
        f.write(struct.pack('I', conv1['kernel_size']))  # 核高
        f.write(struct.pack('I', conv1['kernel_size']))  # 核宽
        f.write(struct.pack('I', 1))  # 步长
        f.write(struct.pack('I', 1))  # 填充
        f.write(struct.pack('B', 1))  # 有偏置
        
        # 写入权重数据 (PyTorch格式: [out_channels, in_channels, kernel_h, kernel_w])
        f.write(conv1['weight'].astype(np.float32).tobytes())
        f.write(conv1['bias'].astype(np.float32).tobytes())
        
        # 第二层: MaxPool (占位符，实际推理中不需要权重)
        f.write(struct.pack('I', 4))  # 层类型: MaxPool
        param_size = 4 * 4  # pool_h, pool_w, stride, padding
        f.write(struct.pack('I', param_size))
        f.write(struct.pack('I', 2))  # pool_h
        f.write(struct.pack('I', 2))  # pool_w
        f.write(struct.pack('I', 2))  # stride
        f.write(struct.pack('I', 0))  # padding
        
        # 第三层: Conv2D
        f.write(struct.pack('I', 1))  # 层类型: Conv2D
        
        conv2 = weights['conv2']
        param_size = (4 + 4 + 4 + 4 + 4 + 4 + 1 +
                     conv2['weight'].size * 4 +
                     conv2['bias'].size * 4)
        
        f.write(struct.pack('I', param_size))
        
        f.write(struct.pack('I', conv2['in_channels']))
        f.write(struct.pack('I', conv2['out_channels']))
        f.write(struct.pack('I', conv2['kernel_size']))
        f.write(struct.pack('I', conv2['kernel_size']))
        f.write(struct.pack('I', 1))
        f.write(struct.pack('I', 1))
        f.write(struct.pack('B', 1))
        
        f.write(conv2['weight'].astype(np.float32).tobytes())
        f.write(conv2['bias'].astype(np.float32).tobytes())
        
        # 第四层: MaxPool
        f.write(struct.pack('I', 4))  # 层类型: MaxPool
        f.write(struct.pack('I', 4 * 4))
        f.write(struct.pack('I', 2))
        f.write(struct.pack('I', 2))
        f.write(struct.pack('I', 2))
        f.write(struct.pack('I', 0))
        
        # 第五层: Linear (全连接)
        f.write(struct.pack('I', 0))  # 层类型: Linear
        
        fc1 = weights['fc1']
        param_size = (4 + 4 + 1 +
                     fc1['weight'].size * 4 +
                     fc1['bias'].size * 4)
        
        f.write(struct.pack('I', param_size))
        
        f.write(struct.pack('I', fc1['in_features']))
        f.write(struct.pack('I', fc1['out_features']))
        f.write(struct.pack('B', 1))
        
        f.write(fc1['weight'].astype(np.float32).tobytes())
        f.write(fc1['bias'].astype(np.float32).tobytes())
        
        # 第六层: Linear (输出层)
        f.write(struct.pack('I', 0))  # 层类型: Linear
        
        fc2 = weights['fc2']
        param_size = (4 + 4 + 1 +
                     fc2['weight'].size * 4 +
                     fc2['bias'].size * 4)
        
        f.write(struct.pack('I', param_size))
        
        f.write(struct.pack('I', fc2['in_features']))
        f.write(struct.pack('I', fc2['out_features']))
        f.write(struct.pack('B', 1))
        
        f.write(fc2['weight'].astype(np.float32).tobytes())
        f.write(fc2['bias'].astype(np.float32).tobytes())
    
    print(f"CNN模型已保存，文件大小: {os.path.getsize(filename)} 字节")

def main():
    """主函数"""
    print("=" * 60)
    print("简单CNN模型训练脚本")
    print("=" * 60)
    
    # 检查PyTorch是否可用
    try:
        import torch
        print(f"PyTorch版本: {torch.__version__}")
    except ImportError:
        print("错误: 需要安装PyTorch")
        print("请运行: pip install torch torchvision")
        return
    
    # 检查MNIST数据
    if not verify_mnist_files('data'):
        print("错误: MNIST数据集未找到或损坏")
        print("请先运行: python download_mnist.py")
        return
    
    # 训练模型
    model = train_cnn_model()
    
    # 提取权重
    weights = extract_model_weights(model)
    
    # 保存权重
    os.makedirs('models', exist_ok=True)
    save_cnn_model_weights(weights, 'models/simple_cnn.bin')
    
    print("\n" + "=" * 60)
    print("CNN模型训练完成！")
    print("权重文件: models/simple_cnn.bin")
    print("=" * 60)

if __name__ == '__main__':
    main()
