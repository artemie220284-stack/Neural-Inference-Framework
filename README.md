# Neural Inference Framework

一个轻量级的C++神经网络推理框架，专注于MNIST手写数字识别。

## 功能特性
- 支持全连接层、卷积层、激活函数（ReLU, Softmax）、池化层
- 高效的Tensor计算
- 预训练模型加载
- MNIST数据集支持
- 模块化设计，易于扩展

## 构建与运行
```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)

# 运行MNIST推理示例
./bin/mnist_inference
```
```neural_inference_framework/
├── CMakeLists.txt                    # 项目构建配置
├── README.md                         # 项目说明文档
├── Containerfile                     # 容器构建文件
├── build/                            # 编译输出目录（已存在）
├── data/                             # 数据集目录
│   ├── t10k-images-idx3-ubyte        # MNIST测试集图像（二进制）
│   ├── t10k-labels-idx1-ubyte        # MNIST测试集标签（二进制）
│   └── train-images-idx3-ubyte       # MNIST训练集图像（可选）
├── models/                           # 预训练模型权重
│   ├── simple_linear.bin             # 简单线性模型权重
│   ├── simple_cnn.bin                # 简单CNN模型权重
│   └── model_format.txt              # 权重文件格式说明
├── scripts/                          # Python辅助脚本
│   ├── download_mnist.py             # 下载MNIST数据集
│   ├── train_simple_model.py         # 训练简单模型（用于验证）
│   ├── train_cnn.py                  # 训练CNN模型
│   ├── export_weights.py             # 导出模型权重到.bin格式
│   └── verify_implementation.py      # 验证C++实现正确性
├── include/                          # 公共头文件（API接口）
│   ├── neural.h                      # 主头文件，包含所有组件
│   ├── core/                         # 核心组件头文件
│   │   ├── tensor.hpp                # Tensor类声明
│   │   └── common.hpp                # 公共类型和宏定义
│   ├── layers/                       # 网络层头文件
│   │   ├── layer.hpp                 # 层基类
│   │   ├── linear.hpp                # 全连接层
│   │   ├── conv2d.hpp                # 卷积层
│   │   ├── activation.hpp            # 激活函数（ReLU, Softmax）
│   │   └── pooling.hpp               # 池化层
│   └── utils/                        # 工具类头文件
│       ├── mnist_loader.hpp          # MNIST数据加载器
│       └── file_utils.hpp            # 文件工具
├── src/                              # C++实现文件
│   ├── core/                         # 核心组件实现
│   │   ├── tensor.cpp                # Tensor类实现
│   │   └── CMakeLists.txt            # 子模块编译配置
│   ├── layers/                       # 网络层实现
│   │   ├── layer.cpp                 # 层基类实现
│   │   ├── linear.cpp                # 全连接层实现
│   │   ├── conv2d.cpp                # 卷积层实现（重点！）
│   │   ├── activation.cpp            # 激活函数实现
│   │   ├── pooling.cpp               # 池化层实现
│   │   └── CMakeLists.txt
│   ├── utils/                        # 工具类实现
│   │   ├── mnist_loader.cpp          # MNIST数据加载器实现
│   │   ├── file_utils.cpp            # 文件工具实现
│   │   └── CMakeLists.txt
│   └── model/                        # 模型容器（新增！）
│       ├── sequential.cpp            # Sequential模型容器
│       └── CMakeLists.txt
├── tests/                            # 单元测试
│   ├── test_tensor.cpp               # Tensor类测试
│   ├── test_linear.cpp               # Linear层测试
│   ├── test_conv2d.cpp               # Conv2D层测试
│   ├── test_model.cpp                # 完整模型测试
│   └── CMakeLists.txt                # 测试编译配置
├── examples/                         # 使用示例（新增！）
│   ├── simple_inference.cpp          # 简单推理示例
│   ├── mnist_inference.cpp           # MNIST推理示例（主程序）
│   └── CMakeLists.txt
└── benchmarks/                       # 性能测试（可选）
    ├── benchmark_tensor.cpp          # Tensor性能测试
    └── benchmark_conv2d.cpp          # Conv2D性能测试
```
```================================================================================
卷积神经网络 (CNN) 结构设计
================================================================================

输入层 (Input)
[28×28×1]       # MNIST图片：28x28像素，1个通道（灰度）

▼
卷积层1 (Conv2D)
[28×28×32]      # 32个3x3卷积核，padding='same'保持尺寸
├─ 激活函数: ReLU
├─ 批量归一化
└─ 输出: 28×28×32

▼
池化层1 (MaxPooling2D)
[14×14×32]      # 2x2最大池化，尺寸减半
├─ Dropout: 0.25
└─ 输出: 14×14×32

▼
卷积层2 (Conv2D)
[14×14×64]      # 64个3x3卷积核
├─ 激活函数: ReLU
├─ 批量归一化
└─ 输出: 14×14×64

▼
池化层2 (MaxPooling2D)
[7×7×64]        # 2x2最大池化，尺寸减半
├─ Dropout: 0.25
└─ 输出: 7×7×64

▼
卷积层3 (Conv2D)
[7×7×128]       # 128个3x3卷积核
├─ 激活函数: ReLU
├─ 批量归一化
└─ 输出: 7×7×128

▼
池化层3 (MaxPooling2D)
[3×3×128]       # 2x2最大池化（7→3）
├─ Dropout: 0.25
└─ 输出: 3×3×128

▼
展平层 (Flatten)
[1152]          # 3×3×128 = 1152个神经元

▼
全连接层 (Dense)
[256]           # 256个神经元
├─ 激活函数: ReLU
├─ 批量归一化
├─ Dropout: 0.5
└─ 输出: 256维向量

▼
输出层 (Dense)
[10]            # 10个神经元对应10个数字 (0-9)
├─ 激活函数: Softmax
└─ 输出: 概率分布

================================================================================
数据流维度变化
================================================================================
Layer              Output Shape        Parameters      Operation
────────────────────────────────────────────────────────────────────────────────
Input              (28, 28, 1)         0              [原始图像]
Conv2D-1           (28, 28, 32)        320            Conv(3×3)×32
BatchNorm-1        (28, 28, 32)        128            Normalization
MaxPooling2D-1     (14, 14, 32)        0              Pool(2×2)
Dropout-1          (14, 14, 32)        0              25%神经元失活
────────────────────────────────────────────────────────────────────────────────
Conv2D-2           (14, 14, 64)        18,496         Conv(3×3)×64
BatchNorm-2        (14, 14, 64)        256            Normalization
MaxPooling2D-2     (7, 7, 64)          0              Pool(2×2)
Dropout-2          (7, 7, 64)          0              25%神经元失活
────────────────────────────────────────────────────────────────────────────────
Conv2D-3           (7, 7, 128)         73,856         Conv(3×3)×128
BatchNorm-3        (7, 7, 128)         512            Normalization
MaxPooling2D-3     (3, 3, 128)         0              Pool(2×2)
Dropout-3          (3, 3, 128)         0              25%神经元失活
────────────────────────────────────────────────────────────────────────────────
Flatten            (1152)              0              3D→1D展平
Dense-1            (256)               295,168        全连接层
BatchNorm-4        (256)               1,024          Normalization
Dropout-4          (256)               0              50%神经元失活
Dense-2 (Output)   (10)                2,570          输出层
────────────────────────────────────────────────────────────────────────────────
Total Parameters: 392,330
Trainable: 391,434
Non-trainable: 896
================================================================================```