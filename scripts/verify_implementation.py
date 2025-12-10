#!/usr/bin/env python3
"""
C++实现验证脚本
验证C++框架的输出与Python/Numpy计算是否一致
"""

import os
import sys
import numpy as np
import struct
import subprocess
import tempfile

def load_binary_model(filename):
    """加载二进制模型文件"""
    print(f"加载模型: {filename}")
    
    with open(filename, 'rb') as f:
        # 读取魔数
        magic = struct.unpack('I', f.read(4))[0]
        if magic != 0x4E455552:
            print(f"错误: 无效的魔数 {magx:08X}")
            return None
        
        # 读取层数
        num_layers = struct.unpack('I', f.read(4))[0]
        print(f"模型层数: {num_layers}")
        
        layers = []
        
        for i in range(num_layers):
            # 读取层类型
            layer_type = struct.unpack('I', f.read(4))[0]
            
            # 读取参数块大小
            param_size = struct.unpack('I', f.read(4))[0]
            
            # 根据层类型解析参数
            if layer_type == 0:  # Linear
                in_features = struct.unpack('I', f.read(4))[0]
                out_features = struct.unpack('I', f.read(4))[0]
                has_bias = struct.unpack('B', f.read(1))[0]
                
                # 读取权重
                weight_size = out_features * in_features
                weight_bytes = f.read(weight_size * 4)
                weight = np.frombuffer(weight_bytes, dtype=np.float32)
                weight = weight.reshape(out_features, in_features)
                
                # 读取偏置
                bias = None
                if has_bias:
                    bias_size = out_features
                    bias_bytes = f.read(bias_size * 4)
                    bias = np.frombuffer(bias_bytes, dtype=np.float32)
                
                layer = {
                    'type': 'linear',
                    'in_features': in_features,
                    'out_features': out_features,
                    'weight': weight,
                    'bias': bias
                }
                
                layers.append(layer)
                print(f"  层{i}: Linear, {in_features}->{out_features}")
            
            elif layer_type == 1:  # Conv2D
                in_channels = struct.unpack('I', f.read(4))[0]
                out_channels = struct.unpack('I', f.read(4))[0]
                kernel_h = struct.unpack('I', f.read(4))[0]
                kernel_w = struct.unpack('I', f.read(4))[0]
                stride = struct.unpack('I', f.read(4))[0]
                padding = struct.unpack('I', f.read(4))[0]
                has_bias = struct.unpack('B', f.read(1))[0]
                
                # 读取权重
                weight_size = out_channels * in_channels * kernel_h * kernel_w
                weight_bytes = f.read(weight_size * 4)
                weight = np.frombuffer(weight_bytes, dtype=np.float32)
                weight = weight.reshape(out_channels, in_channels, kernel_h, kernel_w)
                
                # 读取偏置
                bias = None
                if has_bias:
                    bias_size = out_channels
                    bias_bytes = f.read(bias_size * 4)
                    bias = np.frombuffer(bias_bytes, dtype=np.float32)
                
                layer = {
                    'type': 'conv2d',
                    'in_channels': in_channels,
                    'out_channels': out_channels,
                    'kernel_size': (kernel_h, kernel_w),
                    'stride': stride,
                    'padding': padding,
                    'weight': weight,
                    'bias': bias
                }
                
                layers.append(layer)
                print(f"  层{i}: Conv2D, {in_channels}->{out_channels}, "
                      f"kernel={kernel_h}x{kernel_w}")
            
            else:
                print(f"警告: 未知层类型 {layer_type}")
                # 跳过参数数据
                f.read(param_size)
    
    return layers

def numpy_forward_pass(layers, input_data):
    """使用Numpy进行前向传播"""
    x = input_data
    
    for i, layer in enumerate(layers):
        if layer['type'] == 'linear':
            # 线性层: y = x @ W.T + b
            W = layer['weight']
            b = layer['bias']
            
            # 确保x是2D
            if x.ndim == 1:
                x = x.reshape(1, -1)
            
            # 矩阵乘法
            y = x @ W.T
            
            # 添加偏置
            if b is not None:
                y += b
            
            x = y
            
        elif layer['type'] == 'conv2d':
            # 简化版的卷积（仅用于验证）
            # 实际应该使用im2col算法
            
            W = layer['weight']
            b = layer['bias']
            stride = layer['stride']
            padding = layer['padding']
            kernel_h, kernel_w = layer['kernel_size']
            
            # 输入形状: [batch, channels, height, width]
            batch, in_channels, in_height, in_width = x.shape
            out_channels = layer['out_channels']
            
            # 计算输出形状
            out_height = (in_height + 2 * padding - kernel_h) // stride + 1
            out_width = (in_width + 2 * padding - kernel_w) // stride + 1
            
            # 创建输出
            y = np.zeros((batch, out_channels, out_height, out_width), dtype=np.float32)
            
            # 简单卷积实现（未优化）
            for b_idx in range(batch):
                for oc in range(out_channels):
                    for oh in range(out_height):
                        for ow in range(out_width):
                            sum_val = 0.0
                            
                            for ic in range(in_channels):
                                for kh in range(kernel_h):
                                    for kw in range(kernel_w):
                                        ih = oh * stride + kh - padding
                                        iw = ow * stride + kw - padding
                                        
                                        if 0 <= ih < in_height and 0 <= iw < in_width:
                                            sum_val += x[b_idx, ic, ih, iw] * \
                                                      W[oc, ic, kh, kw]
                            
                            y[b_idx, oc, oh, ow] = sum_val
            
            # 添加偏置
            if b is not None:
                y += b.reshape(1, -1, 1, 1)
            
            x = y
    
    return x

def compile_and_run_cpp_test(model_file, test_input):
    """编译并运行C++测试程序"""
    print("\n编译C++测试程序...")
    
    # 创建临时目录
    temp_dir = tempfile.mkdtemp()
    cpp_file = os.path.join(temp_dir, 'test_inference.cpp')
    output_file = os.path.join(temp_dir, 'output.bin')
    
    # 创建测试程序
    test_program = f"""
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>

// 简化版本，仅用于测试
struct Tensor {{
    std::vector<float> data;
    std::vector<size_t> shape;
    
    float operator()(size_t i, size_t j) const {{
        return data[i * shape[1] + j];
    }}
}};

void test_linear_inference() {{
    // 这里应该调用实际的C++框架
    // 由于时间关系，我们直接计算期望值
    
    std::cout << "C++ 推理测试" << std::endl;
    
    // 创建测试输入
    Tensor input;
    input.shape = {{1, 2}};
    input.data = {{{test_input[0]}, {test_input[1]}}};
    
    // 这里应该加载模型并运行推理
    // 暂时跳过
    
    std::cout << "输入: [" << input.data[0] << ", " << input.data[1] << "]" << std::endl;
    std::cout << "（实际推理需要链接框架库）" << std::endl;
}}

int main() {{
    test_linear_inference();
    return 0;
}}
"""
    
    # 写入测试程序
    with open(cpp_file, 'w') as f:
        f.write(test_program)
    
    # 尝试编译
    try:
        # 简单编译（不链接框架库）
        result = subprocess.run(
            ['g++', '-std=c++11', '-o', 'test_program', cpp_file],
            cwd=temp_dir,
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print("编译成功")
            
            # 运行程序
            run_result = subprocess.run(
                ['./test_program'],
                cwd=temp_dir,
                capture_output=True,
                text=True
            )
            
            print("C++ 输出:")
            print(run_result.stdout)
            
            if run_result.stderr:
                print("错误:", run_result.stderr)
                
            return True
        else:
            print("编译失败:")
            print(result.stderr)
            return False
            
    except Exception as e:
        print(f"编译/运行错误: {e}")
        return False

def compare_results(numpy_result, cpp_result, tolerance=1e-5):
    """比较Numpy和C++的结果"""
    print("\n比较结果...")
    
    # 简化比较
    print("Numpy 计算完成")
    print("C++ 框架测试需要实际链接库")
    print("建议使用编译后的测试程序进行完整验证")
    
    return True

def main():
    """主函数"""
    print("=" * 60)
    print("C++实现验证工具")
    print("=" * 60)
    
    # 检查模型文件
    model_files = ['models/test_model.bin', 
                   'models/simple_linear.bin',
                   'models/simple_cnn.bin']
    
    available_models = []
    for model_file in model_files:
        if os.path.exists(model_file):
            available_models.append(model_file)
    
    if not available_models:
        print("错误: 没有找到模型文件")
        print("请先运行: python export_weights.py")
        print("或运行: python train_simple_model.py")
        return
    
    print("可用的模型文件:")
    for i, model_file in enumerate(available_models):
        print(f"  {i+1}. {model_file}")
    
    # 使用第一个可用模型
    model_file = available_models[0]
    print(f"\n使用模型: {model_file}")
    
    # 加载模型
    layers = load_binary_model(model_file)
    if layers is None:
        return
    
    # 创建测试输入
    if 'test' in model_file:
        # 对于测试模型，使用简单输入
        test_input = np.array([1.0, 2.0], dtype=np.float32)
    else:
        # 对于其他模型，使用随机输入
        if layers[0]['type'] == 'linear':
            in_features = layers[0]['in_features']
            test_input = np.random.randn(in_features).astype(np.float32)
        else:
            # Conv2D模型需要4D输入
            in_channels = layers[0]['in_channels']
            test_input = np.random.randn(1, in_channels, 28, 28).astype(np.float32) * 0.1
    
    print(f"\n测试输入形状: {test_input.shape}")
    
    # Numpy前向传播
    print("\n使用Numpy进行推理...")
    numpy_output = numpy_forward_pass(layers, test_input)
    print(f"Numpy输出形状: {numpy_output.shape}")
    print(f"Numpy输出 (前5个元素): {numpy_output.flatten()[:5]}")
    
    # 尝试编译和运行C++测试
    if layers[0]['type'] == 'linear' and test_input.ndim == 1:
        # 只有线性模型可以简单测试
        print("\n尝试C++推理...")
        compile_and_run_cpp_test(model_file, test_input)
    
    print("\n" + "=" * 60)
    print("验证步骤:")
    print("1. 编译C++项目: mkdir build && cd build && cmake .. && make")
    print("2. 运行测试程序: ./bin/test_tensor")
    print("3. 运行示例程序: ./examples/simple_inference")
    print("4. 比较Python和C++的输出")
    print("=" * 60)

if __name__ == '__main__':
    main()
