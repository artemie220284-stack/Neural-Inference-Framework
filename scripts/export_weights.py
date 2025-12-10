#!/usr/bin/env python3
"""
模型权重导出脚本
将PyTorch/TensorFlow模型转换为框架的二进制格式
"""

import os
import sys
import numpy as np
import struct

def export_simple_test_model():
    """导出一个简单的测试模型（用于快速验证）"""
    print("创建简单测试模型...")
    
    # 创建一个极简模型：2输入 -> 3输出
    # 用于验证框架的基本功能
    
    np.random.seed(42)
    
    # 第一层: 2 -> 3
    W1 = np.array([[0.1, 0.2],
                   [0.3, 0.4],
                   [0.5, 0.6]], dtype=np.float32)
    b1 = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    
    # 第二层: 3 -> 2
    W2 = np.array([[0.1, 0.2, 0.3],
                   [0.4, 0.5, 0.6]], dtype=np.float32)
    b2 = np.array([0.1, 0.2], dtype=np.float32)
    
    model_data = {
        'layers': [
            {
                'type': 'linear',
                'in_features': 2,
                'out_features': 3,
                'weight': W1,
                'bias': b1
            },
            {
                'type': 'linear',
                'in_features': 3,
                'out_features': 2,
                'weight': W2,
                'bias': b2
            }
        ]
    }
    
    return model_data

def export_to_binary(model_data, filename):
    """将模型数据导出为二进制格式"""
    print(f"导出到: {filename}")
    
    with open(filename, 'wb') as f:
        # 写入魔数
        f.write(struct.pack('I', 0x4E455552))  # 'NEUR'
        
        # 写入层数
        f.write(struct.pack('I', len(model_data['layers'])))
        
        for layer in model_data['layers']:
            if layer['type'] == 'linear':
                # 层类型
                f.write(struct.pack('I', 0))  # Linear = 0
                
                # 参数数据
                W = layer['weight']
                b = layer['bias']
                
                # 计算参数块大小
                param_size = (4 + 4 + 1 +  # in_features, out_features, has_bias
                             W.size * 4 +  # 权重
                             b.size * 4)   # 偏置
                
                f.write(struct.pack('I', param_size))
                
                # 写入参数
                f.write(struct.pack('I', layer['in_features']))
                f.write(struct.pack('I', layer['out_features']))
                f.write(struct.pack('B', 1))  # 有偏置
                
                # 写入权重（行优先）
                f.write(W.astype(np.float32).tobytes())
                f.write(b.astype(np.float32).tobytes())
    
    print(f"导出完成！文件大小: {os.path.getsize(filename)} 字节")

def generate_test_inputs():
    """生成测试输入数据"""
    print("\n生成测试数据...")
    
    # 创建测试输入
    test_inputs = [
        np.array([1.0, 2.0], dtype=np.float32),
        np.array([-1.0, 0.5], dtype=np.float32),
        np.array([0.0, 0.0], dtype=np.float32)
    ]
    
    # 计算期望输出（手动计算）
    expected_outputs = []
    W1 = np.array([[0.1, 0.2],
                   [0.3, 0.4],
                   [0.5, 0.6]], dtype=np.float32)
    b1 = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    
    W2 = np.array([[0.1, 0.2, 0.3],
                   [0.4, 0.5, 0.6]], dtype=np.float32)
    b2 = np.array([0.1, 0.2], dtype=np.float32)
    
    for inp in test_inputs:
        # 第一层: inp @ W1.T + b1
        layer1 = inp @ W1.T + b1
        # 第二层: layer1 @ W2.T + b2
        layer2 = layer1 @ W2.T + b2
        expected_outputs.append(layer2)
    
    # 保存测试数据
    test_data = {
        'inputs': test_inputs,
        'expected_outputs': expected_outputs,
        'description': '简单2层线性模型测试数据'
    }
    
    return test_data

def save_test_data(test_data, filename):
    """保存测试数据"""
    print(f"保存测试数据到: {filename}")
    
    with open(filename, 'wb') as f:
        # 写入测试数据数量
        num_tests = len(test_data['inputs'])
        f.write(struct.pack('I', num_tests))
        
        for i in range(num_tests):
            inp = test_data['inputs'][i]
            out = test_data['expected_outputs'][i]
            
            # 写入输入数据
            f.write(struct.pack('I', len(inp)))
            f.write(inp.astype(np.float32).tobytes())
            
            # 写入期望输出
            f.write(struct.pack('I', len(out)))
            f.write(out.astype(np.float32).tobytes())
    
    print(f"测试数据已保存: {filename}")

def main():
    """主函数"""
    print("=" * 60)
    print("模型权重导出工具")
    print("=" * 60)
    
    # 创建models目录
    os.makedirs('models', exist_ok=True)
    os.makedirs('test_data', exist_ok=True)
    
    # 导出简单测试模型
    model_data = export_simple_test_model()
    export_to_binary(model_data, 'models/test_model.bin')
    
    # 生成测试数据
    test_data = generate_test_inputs()
    save_test_data(test_data, 'test_data/test_inputs.bin')
    
    # 创建README文件
    with open('models/README.txt', 'w') as f:
        f.write("模型权重文件说明\n")
        f.write("=" * 40 + "\n")
        f.write("1. test_model.bin - 简单测试模型 (2->3->2)\n")
        f.write("   用于验证框架的基本功能\n")
        f.write("2. simple_linear.bin - 简单线性模型 (由train_simple_model.py生成)\n")
        f.write("3. simple_cnn.bin - 简单CNN模型 (由train_cnn.py生成)\n")
        f.write("\n")
        f.write("测试数据:\n")
        f.write("test_data/test_inputs.bin - 测试输入和期望输出\n")
    
    print("\n" + "=" * 60)
    print("导出完成！")
    print("\n可用的模型文件:")
    print("  models/test_model.bin - 简单测试模型")
    print("  models/simple_linear.bin - 运行 train_simple_model.py 生成")
    print("  models/simple_cnn.bin - 运行 train_cnn.py 生成")
    print("\n测试数据:")
    print("  test_data/test_inputs.bin - 测试用例")
    print("=" * 60)

if __name__ == '__main__':
    main()
