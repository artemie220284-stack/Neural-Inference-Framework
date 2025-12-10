#include "../include/neural.h"
#include <iostream>
#include <chrono>

/**
 * @brief 简单的神经网络推理示例
 * 
 * 这个示例展示了如何使用框架构建一个简单的多层感知机(MLP)
 * 并对随机输入进行推理。
 */

using namespace neural;

// 创建一个简单的多层感知机模型
class SimpleMLP {
private:
    Linear layer1{4, 8};  // 输入4个特征，输出8个特征
    Linear layer2{8, 4};  // 输入8个特征，输出4个特征
    Linear layer3{4, 2};  // 输入4个特征，输出2个特征（二分类）
    ReLU relu;
    Softmax softmax;

public:
    SimpleMLP() {
        // 初始化权重（在实际应用中，应该从文件加载预训练权重）
        initialize_weights();
    }
    
    void initialize_weights() {
        // 为演示目的，使用随机权重
        // 在实际应用中，应该从训练好的模型中加载权重
        
        // 第一层权重
        layer1.set_weights(
            Tensor({8, 4}).random_uniform(-0.1f, 0.1f),
            Tensor({8}).random_uniform(-0.1f, 0.1f)
        );
        
        // 第二层权重
        layer2.set_weights(
            Tensor({4, 8}).random_uniform(-0.1f, 0.1f),
            Tensor({4}).random_uniform(-0.1f, 0.1f)
        );
        
        // 第三层权重
        layer3.set_weights(
            Tensor({2, 4}).random_uniform(-0.1f, 0.1f),
            Tensor({2}).random_uniform(-0.1f, 0.1f)
        );
    }
    
    // 前向传播
    Tensor forward(const Tensor& input) {
        // 输入形状应为 [batch_size, 4]
        NEURAL_ASSERT(input.ndim() == 2, "Input must be 2D");
        NEURAL_ASSERT(input.shape()[1] == 4, "Input must have 4 features");
        
        // Layer1 -> ReLU -> Layer2 -> ReLU -> Layer3 -> Softmax
        Tensor x = layer1.forward(input);
        x = relu.forward(x);
        
        x = layer2.forward(x);
        x = relu.forward(x);
        
        x = layer3.forward(x);
        x = softmax.forward(x);
        
        return x;
    }
    
    // 预测函数（返回类别索引）
    int predict(const Tensor& input) {
        Tensor output = forward(input);
        
        // 找到最大概率的索引
        int predicted_class = 0;
        float max_prob = output[0];
        
        for (int i = 1; i < output.size(); ++i) {
            if (output[i] > max_prob) {
                max_prob = output[i];
                predicted_class = i;
            }
        }
        
        return predicted_class;
    }
    
    // 打印模型信息
    void print_info() const {
        std::cout << "Simple MLP Model Architecture:" << std::endl;
        std::cout << "  Input: 4 features" << std::endl;
        std::cout << "  Layer1: Linear(4 -> 8)" << std::endl;
        std::cout << "  Activation: ReLU" << std::endl;
        std::cout << "  Layer2: Linear(8 -> 4)" << std::endl;
        std::cout << "  Activation: ReLU" << std::endl;
        std::cout << "  Layer3: Linear(4 -> 2)" << std::endl;
        std::cout << "  Output: Softmax (2 classes)" << std::endl;
    }
};

// 演示Tensor的基本操作
void demonstrate_tensor_operations() {
    std::cout << "\n=== Tensor Operations Demo ===" << std::endl;
    
    // 1. 创建Tensor
    std::cout << "1. Creating tensors..." << std::endl;
    Tensor a = {{1.0f, 2.0f, 3.0f},
                {4.0f, 5.0f, 6.0f}};
    Tensor b = {{0.1f, 0.2f, 0.3f},
                {0.4f, 0.5f, 0.6f}};
    
    std::cout << "   Tensor A shape: [" << a.shape()[0] << ", " << a.shape()[1] << "]" << std::endl;
    std::cout << "   Tensor B shape: [" << b.shape()[0] << ", " << b.shape()[1] << "]" << std::endl;
    
    // 2. 逐元素运算
    std::cout << "\n2. Element-wise operations..." << std::endl;
    Tensor c = a + b;
    Tensor d = a * b;
    std::cout << "   A + B (element-wise) first element: " << c(0, 0) << std::endl;
    std::cout << "   A * B (element-wise) first element: " << d(0, 0) << std::endl;
    
    // 3. 矩阵乘法
    std::cout << "\n3. Matrix multiplication..." << std::endl;
    Tensor a_transposed = a.transpose();
    Tensor e = a.matmul(a_transposed);
    std::cout << "   A * A^T shape: [" << e.shape()[0] << ", " << e.shape()[1] << "]" << std::endl;
    
    // 4. 激活函数
    std::cout << "\n4. Activation functions..." << std::endl;
    Tensor relu_result = a.relu();
    std::cout << "   ReLU of A: first element: " << relu_result(0, 0) << std::endl;
    
    // 5. 形状操作
    std::cout << "\n5. Reshape operations..." << std::endl;
    Tensor flattened = a.flatten();
    std::cout << "   Flattened A shape: [" << flattened.shape()[0] << "]" << std::endl;
    
    Tensor reshaped = a.reshape({3, 2});
    std::cout << "   Reshaped A to [3, 2], element (2,1): " << reshaped(2, 1) << std::endl;
}

// 演示神经网络推理
// 演示神经网络推理
void demonstrate_neural_inference() {
    std::cout << "\n=== Neural Network Inference Demo ===" << std::endl;

    // 创建模型
    SimpleMLP model;
    model.print_info();

    // 创建测试输入（batch_size=3，每个样本有4个特征）
    std::cout << "\nCreating test input (batch_size=3, features=4)..." << std::endl;
    Tensor input = {{1.0f, 0.5f, -0.5f, 0.2f},
                    {0.8f, -0.3f, 0.9f, 0.1f},
                    {-0.2f, 0.7f, 0.4f, -0.6f}};

    std::cout << "Input shape: [" << input.shape()[0] << ", " << input.shape()[1] << "]" << std::endl;

    // 执行推理
    std::cout << "\nPerforming inference..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();

    Tensor output = model.forward(input);

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

    std::cout << "Inference completed in " << duration.count() << " microseconds" << std::endl;
    std::cout << "Output shape: [" << output.shape()[0] << ", " << output.shape()[1] << "]" << std::endl;

    // 显示结果
    std::cout << "\nPredictions:" << std::endl;
    for (int i = 0; i < input.shape()[0]; ++i) {
        // 提取单个样本进行预测（正确的方法）
        Tensor single_sample = {{input(i, 0), input(i, 1), input(i, 2), input(i, 3)}};
        int prediction = model.predict(single_sample);
        std::cout << "  Sample " << i << ": predicted class = " << prediction << std::endl;

        // 显示概率分布
        std::cout << "    Class probabilities: [";
        for (int j = 0; j < output.shape()[1]; ++j) {
            std::cout << output(i, j);
            if (j < output.shape()[1] - 1) std::cout << ", ";
        }
        std::cout << "]" << std::endl;
    }

    // 验证softmax属性
    std::cout << "\nVerifying Softmax properties:" << std::endl;
    for (int i = 0; i < output.shape()[0]; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < output.shape()[1]; ++j) {
            sum += output(i, j);
        }
        std::cout << "  Sample " << i << " probability sum: " << sum << " (should be ~1.0)" << std::endl;
    }
}
// 演示模型序列化
void demonstrate_serialization() {
    std::cout << "\n=== Model Serialization Demo ===" << std::endl;
    
    // 创建一个简单的线性层
    Linear linear(3, 2);
    linear.set_weights(
        Tensor({{0.1f, 0.2f, 0.3f},
                {0.4f, 0.5f, 0.6f}}),
        Tensor({0.1f, 0.2f})
    );
    
    // 序列化到文件
    std::string filename = "linear_layer.bin";
    std::cout << "Serializing Linear layer to " << filename << "..." << std::endl;
    
    std::ofstream out_file(filename, std::ios::binary);
    linear.serialize(out_file);
    out_file.close();
    
    std::cout << "Serialization complete." << std::endl;
    
    // 从文件加载
    std::cout << "Loading Linear layer from " << filename << "..." << std::endl;
    
    std::ifstream in_file(filename, std::ios::binary);
    Linear loaded;
    loaded.deserialize(in_file);
    in_file.close();
    
    std::cout << "Deserialization complete." << std::endl;
    
    // 测试加载的层
    Tensor test_input = {{1.0f, 2.0f, 3.0f}};
    Tensor original_output = linear.forward(test_input);
    Tensor loaded_output = loaded.forward(test_input);
    
    std::cout << "Original layer output: [" << original_output(0, 0) << ", " << original_output(0, 1) << "]" << std::endl;
    std::cout << "Loaded layer output: [" << loaded_output(0, 0) << ", " << loaded_output(0, 1) << "]" << std::endl;
    
    // 验证结果是否一致
    if (std::abs(original_output(0, 0) - loaded_output(0, 0)) < 1e-6 &&
        std::abs(original_output(0, 1) - loaded_output(0, 1)) < 1e-6) {
        std::cout << "✓ Serialization/Deserialization successful!" << std::endl;
    } else {
        std::cout << "✗ Serialization/Deserialization failed!" << std::endl;
    }
    
    // 清理文件
    std::remove(filename.c_str());
    std::cout << "Temporary file removed." << std::endl;
}

int main() {
    std::cout << "==========================================" << std::endl;
    std::cout << "Neural Network Framework - Simple Inference Example" << std::endl;
    std::cout << "==========================================" << std::endl;
    
    try {
        // 演示Tensor操作
        demonstrate_tensor_operations();
        
        // 演示神经网络推理
        demonstrate_neural_inference();
        
        // 演示模型序列化
        demonstrate_serialization();
        
        std::cout << "\n==========================================" << std::endl;
        std::cout << "Example completed successfully!" << std::endl;
        std::cout << "==========================================" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "\nError: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
