#!/usr/bin/env python3
"""
简单模型训练脚本
训练一个简单的线性模型用于验证框架
"""

import os
import numpy as np
import struct
from download_mnist import verify_mnist_files

def load_mnist(images_path, labels_path, max_samples=None):
    """加载MNIST数据集"""
    with open(images_path, 'rb') as f:
        magic, num, rows, cols = struct.unpack('>IIII', f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows, cols)
    
    with open(labels_path, 'rb') as f:
        magic, num = struct.unpack('>II', f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    
    if max_samples:
        images = images[:max_samples]
        labels = labels[:max_samples]
    
    # 归一化到 [0, 1]
    images = images.astype(np.float32) / 255.0
    # 展平图像: (num, 28, 28) -> (num, 784)
    images = images.reshape(images.shape[0], -1)
    
    return images, labels

def train_simple_linear_model():
    """训练一个简单的线性模型"""
    print("训练简单线性模型...")
    
    # 加载少量训练数据
    print("加载MNIST数据...")
    train_images, train_labels = load_mnist('data/train-images-idx3-ubyte',
                                           'data/train-labels-idx1-ubyte',
                                           max_samples=1000)
    
    test_images, test_labels = load_mnist('data/t10k-images-idx3-ubyte',
                                         'data/t10k-labels-idx1-ubyte',
                                         max_samples=100)
    
    # 为了简化，我们只区分数字0和1（二分类）
    mask = (train_labels == 0) | (train_labels == 1)
    train_images = train_images[mask]
    train_labels = train_labels[mask]
    
    mask = (test_labels == 0) | (test_labels == 1)
    test_images = test_images[mask]
    test_labels = test_labels[mask]
    
    # 将标签转换为0/1
    train_labels = (train_labels == 1).astype(np.float32)
    test_labels = (test_labels == 1).astype(np.float32)
    
    print(f"训练集: {len(train_images)} 个样本")
    print(f"测试集: {len(test_images)} 个样本")
    
    # 模型参数
    input_size = 784  # 28*28
    hidden_size = 64
    output_size = 1   # 二分类
    
    # 初始化权重（简单随机初始化）
    np.random.seed(42)
    
    # 第一层权重和偏置
    W1 = np.random.randn(hidden_size, input_size).astype(np.float32) * 0.1
    b1 = np.zeros(hidden_size, dtype=np.float32)
    
    # 第二层权重和偏置
    W2 = np.random.randn(output_size, hidden_size).astype(np.float32) * 0.1
    b2 = np.zeros(output_size, dtype=np.float32)
    
    # 训练参数
    learning_rate = 0.01
    epochs = 10
    batch_size = 32
    
    print("\n开始训练...")
    for epoch in range(epochs):
        epoch_loss = 0
        correct = 0
        
        # 随机打乱数据
        indices = np.random.permutation(len(train_images))
        train_images = train_images[indices]
        train_labels = train_labels[indices]
        
        for i in range(0, len(train_images), batch_size):
            # 获取批次
            batch_end = min(i + batch_size, len(train_images))
            X_batch = train_images[i:batch_end]
            y_batch = train_labels[i:batch_end].reshape(-1, 1)
            
            # 前向传播
            # 第一层: Linear + ReLU
            z1 = X_batch @ W1.T + b1  # (batch, hidden)
            a1 = np.maximum(0, z1)    # ReLU
            
            # 第二层: Linear + Sigmoid
            z2 = a1 @ W2.T + b2       # (batch, 1)
            # Sigmoid
            a2 = 1 / (1 + np.exp(-z2))
            
            # 计算损失（二元交叉熵）
            loss = -np.mean(y_batch * np.log(a2 + 1e-8) + 
                           (1 - y_batch) * np.log(1 - a2 + 1e-8))
            epoch_loss += loss * len(X_batch)
            
            # 计算准确率
            predictions = (a2 > 0.5).astype(np.float32)
            correct += np.sum(predictions == y_batch)
            
            # 反向传播
            # 输出层梯度
            dz2 = a2 - y_batch  # (batch, 1)
            dW2 = dz2.T @ a1 / len(X_batch)  # (1, hidden)
            db2 = np.mean(dz2, axis=0)  # (1,)
            
            # 隐藏层梯度
            da1 = dz2 @ W2  # (batch, hidden)
            dz1 = da1 * (z1 > 0)  # ReLU导数
            dW1 = dz1.T @ X_batch / len(X_batch)  # (hidden, input)
            db1 = np.mean(dz1, axis=0)  # (hidden,)
            
            # 更新权重
            W2 -= learning_rate * dW2
            b2 -= learning_rate * db2
            W1 -= learning_rate * dW1
            b1 -= learning_rate * db1
        
        # 计算测试集准确率
        z1_test = test_images @ W1.T + b1
        a1_test = np.maximum(0, z1_test)
        z2_test = a1_test @ W2.T + b2
        a2_test = 1 / (1 + np.exp(-z2_test))
        test_pred = (a2_test > 0.5).astype(np.float32)
        test_acc = np.mean(test_pred == test_labels.reshape(-1, 1))
        
        train_acc = correct / len(train_images)
        
        print(f"Epoch {epoch+1}/{epochs}: "
              f"Loss: {epoch_loss/len(train_images):.4f}, "
              f"Train Acc: {train_acc:.4f}, "
              f"Test Acc: {test_acc:.4f}")
    
    print("\n训练完成！")
    return {
        'W1': W1, 'b1': b1,
        'W2': W2, 'b2': b2,
        'input_size': input_size,
        'hidden_size': hidden_size,
        'output_size': output_size
    }

def save_simple_model_weights(model_params, filename):
    """保存简单模型权重到二进制文件"""
    print(f"\n保存模型权重到: {filename}")
    
    with open(filename, 'wb') as f:
        # 写入魔数
        f.write(struct.pack('I', 0x4E455552))  # 'NEUR'
        
        # 第一层 (Linear)
        f.write(struct.pack('I', 0))  # 层类型: Linear
        
        # 参数数据
        W1 = model_params['W1']
        b1 = model_params['b1']
        
        # 计算参数块长度
        param_size = (4 + 4 + 1 +  # in_features, out_features, has_bias
                     W1.size * 4 +  # 权重数据
                     b1.size * 4)   # 偏置数据
        
        f.write(struct.pack('I', param_size))
        
        # 写入Linear层参数
        in_features = W1.shape[1]
        out_features = W1.shape[0]
        has_bias = 1
        
        f.write(struct.pack('I', in_features))
        f.write(struct.pack('I', out_features))
        f.write(struct.pack('B', has_bias))
        
        # 写入权重数据（行优先）
        f.write(W1.astype(np.float32).tobytes())
        f.write(b1.astype(np.float32).tobytes())
        
        # 第二层 (Linear)
        f.write(struct.pack('I', 0))  # 层类型: Linear
        
        W2 = model_params['W2']
        b2 = model_params['b2']
        
        param_size = (4 + 4 + 1 +  # in_features, out_features, has_bias
                     W2.size * 4 +  # 权重数据
                     b2.size * 4)   # 偏置数据
        
        f.write(struct.pack('I', param_size))
        
        in_features = W2.shape[1]
        out_features = W2.shape[0]
        
        f.write(struct.pack('I', in_features))
        f.write(struct.pack('I', out_features))
        f.write(struct.pack('B', has_bias))
        
        f.write(W2.astype(np.float32).tobytes())
        f.write(b2.astype(np.float32).tobytes())
    
    print(f"模型已保存，文件大小: {os.path.getsize(filename)} 字节")

def main():
    """主函数"""
    print("=" * 60)
    print("简单线性模型训练脚本")
    print("=" * 60)
    
    # 检查MNIST数据
    if not verify_mnist_files('data'):
        print("错误: MNIST数据集未找到或损坏")
        print("请先运行: python download_mnist.py")
        return
    
    # 训练模型
    model_params = train_simple_linear_model()
    
    # 保存权重
    os.makedirs('models', exist_ok=True)
    save_simple_model_weights(model_params, 'models/simple_linear.bin')
    
    print("\n" + "=" * 60)
    print("简单线性模型训练完成！")
    print("权重文件: models/simple_linear.bin")
    print("=" * 60)

if __name__ == '__main__':
    main()
