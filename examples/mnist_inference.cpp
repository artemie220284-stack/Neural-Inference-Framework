#include "../include/neural.h"
#include <iostream>
#include <chrono>
#include <iomanip>
#include <vector>
#include <unistd.h>
/**
 * @brief MNIST手写数字识别推理示例
 * 
 * 这个示例展示了如何：
 * 1. 加载MNIST数据集
 * 2. 构建一个简单的CNN模型
 * 3. 对MNIST图像进行推理
 * 4. 评估模型准确率
 */

using namespace neural;

// 定义一个简单的CNN模型用于MNIST识别
class SimpleMNISTCNN {
private:
    // 注意：由于Conv2D和MaxPool层尚未完全实现，这里先用占位符
    // 在实际实现中，应该包含：
    // Conv2D conv1{1, 8, 3};  // 1输入通道，8输出通道，3x3卷积核
    // MaxPool2D pool1{2, 2};   // 2x2池化
    // Conv2D conv2{8, 16, 3}; // 8输入通道，16输出通道，3x3卷积核
    // MaxPool2D pool2{2, 2};   // 2x2池化
    Linear flatten_to_dense{7*7*16, 128};  // 假设经过两次池化后特征图大小为7x7
    Linear dense1{128, 64};
    Linear dense2{64, 10};  // 10个数字类别
    ReLU relu;
    Softmax softmax;
    
    // 临时使用：用全连接层模拟CNN
    bool use_simplified_model = true;
    Linear simplified_conv1{28*28, 128};  // 将28x28图像展平
    Linear simplified_dense1{128, 64};
    Linear simplified_dense2{64, 10};

public:
    SimpleMNISTCNN(bool simplified = true) : use_simplified_model(simplified) {
        if (use_simplified_model) {
            initialize_simplified_weights();
        } else {
            initialize_cnn_weights();
        }
    }
    
    void initialize_simplified_weights() {
        // 为简化模型初始化随机权重
        // 在实际应用中，应该从训练好的模型中加载权重
        
        std::cout << "Initializing simplified model weights..." << std::endl;
        
        simplified_conv1.set_weights(
            Tensor({128, 28*28}).random_uniform(-0.1f, 0.1f),
            Tensor({128}).random_uniform(-0.1f, 0.1f)
        );
        
        simplified_dense1.set_weights(
            Tensor({64, 128}).random_uniform(-0.1f, 0.1f),
            Tensor({64}).random_uniform(-0.1f, 0.1f)
        );
        
        simplified_dense2.set_weights(
            Tensor({10, 64}).random_uniform(-0.1f, 0.1f),
            Tensor({10}).random_uniform(-0.1f, 0.1f)
        );
    }
    
    void initialize_cnn_weights() {
        // CNN模型的权重初始化
        // 在实际实现中需要初始化卷积层权重
        
        // 这里暂时留空，等Conv2D实现后再完善
    }
    
    // 简化模型的前向传播（使用全连接层模拟CNN）
    Tensor simplified_forward(const Tensor& input) {
        // 输入形状应为 [batch_size, 1, 28, 28]
        NEURAL_ASSERT(input.ndim() == 4, "Input must be 4D [batch, channels, height, width]");
        NEURAL_ASSERT(input.shape()[1] == 1, "Input must have 1 channel (grayscale)");
        NEURAL_ASSERT(input.shape()[2] == 28, "Input height must be 28");
        NEURAL_ASSERT(input.shape()[3] == 28, "Input width must be 28");
        
        std::size_t batch_size = input.shape()[0];
        
        // 展平输入: [batch, 1, 28, 28] -> [batch, 784]
        Tensor flattened = input.reshape({batch_size, 28*28});
        
        // 简化CNN：三个全连接层模拟卷积+全连接
        Tensor x = simplified_conv1.forward(flattened);
        x = relu.forward(x);
        
        x = simplified_dense1.forward(x);
        x = relu.forward(x);
        
        x = simplified_dense2.forward(x);
        x = softmax.forward(x);
        
        return x;
    }
    
    // CNN模型的前向传播（待实现）
    Tensor cnn_forward(const Tensor& input) {
        // 等Conv2D和MaxPool实现后再完善
        throw NeuralException("CNN forward not implemented yet");
    }
    
    // 统一前向传播接口
    Tensor forward(const Tensor& input) {
        if (use_simplified_model) {
            return simplified_forward(input);
        } else {
            return cnn_forward(input);
        }
    }
    
    // 预测函数（返回预测的类别）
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
    
    // 批量预测
    std::vector<int> predict_batch(const Tensor& batch_input) {
        Tensor batch_output = forward(batch_input);
        std::size_t batch_size = batch_output.shape()[0];
        
        std::vector<int> predictions(batch_size);
        
        for (std::size_t i = 0; i < batch_size; ++i) {
            int predicted_class = 0;
            float max_prob = batch_output(i, 0);
            
            for (int j = 1; j < 10; ++j) {
                if (batch_output(i, j) > max_prob) {
                    max_prob = batch_output(i, j);
                    predicted_class = j;
                }
            }
            
            predictions[i] = predicted_class;
        }
        
        return predictions;
    }
    
    // 打印模型信息
    void print_info() const {
        std::cout << "MNIST CNN Model Architecture:" << std::endl;
        
        if (use_simplified_model) {
            std::cout << "  (Using simplified fully-connected model)" << std::endl;
            std::cout << "  Input: 28x28 grayscale image" << std::endl;
            std::cout << "  Flatten: 28x28 -> 784" << std::endl;
            std::cout << "  Linear1: 784 -> 128" << std::endl;
            std::cout << "  ReLU" << std::endl;
            std::cout << "  Linear2: 128 -> 64" << std::endl;
            std::cout << "  ReLU" << std::endl;
            std::cout << "  Linear3: 64 -> 10" << std::endl;
            std::cout << "  Output: Softmax (10 classes)" << std::endl;
        } else {
            std::cout << "  Input: 28x28 grayscale image" << std::endl;
            std::cout << "  Conv2D: 1->8 channels, 3x3 kernel" << std::endl;
            std::cout << "  ReLU" << std::endl;
            std::cout << "  MaxPool: 2x2" << std::endl;
            std::cout << "  Conv2D: 8->16 channels, 3x3 kernel" << std::endl;
            std::cout << "  ReLU" << std::endl;
            std::cout << "  MaxPool: 2x2" << std::endl;
            std::cout << "  Flatten: 7x7x16 -> 784" << std::endl;
            std::cout << "  Linear: 784 -> 128" << std::endl;
            std::cout << "  ReLU" << std::endl;
            std::cout << "  Linear: 128 -> 10" << std::endl;
            std::cout << "  Output: Softmax (10 classes)" << std::endl;
        }
    }
};

// 演示MNIST数据集加载
void demonstrate_mnist_loading() {
    std::cout << "\n=== MNIST Dataset Loading Demo ===" << std::endl;
    
    try {
        std::cout << "Loading MNIST training data (first 10 samples)..." << std::endl;

        // 首先验证数据目录
        std::cout << "Validating MNIST data files..." << std::endl;

        // 检查当前数据目录
        std::string data_dir = "../../data";
        std::cout << "Checking data directory: " << data_dir << std::endl;

        // 使用新的验证功能
        bool is_valid = MNISTLoader::check_data_directory(data_dir);

        if (!is_valid) {
            std::cout << "\nWARNING: MNIST data validation failed!" << std::endl;
            std::cout << "Attempting to continue with loading..." << std::endl;
        }

        // 加载前10个训练样本
        auto train_data = MNISTLoader::load_train(10);
        
        std::cout << "Loaded " << train_data.count << " training samples" << std::endl;
        
        if (train_data.count > 0) {
            // 显示第一个样本
            std::cout << "\nFirst sample:" << std::endl;
            std::cout << "  Label: " << train_data.labels[0] << std::endl;
            std::cout << "  Image shape: [1, " << train_data.images[0].shape()[1] << ", " 
                      << train_data.images[0].shape()[2] << "]" << std::endl;
            
            // 以ASCII艺术形式显示图像
            std::cout << "\nASCII representation:" << std::endl;
            MNISTLoader::display_image(train_data.images[0]);
            
            // 将图像转换为batch Tensor
            std::cout << "\nConverting images to batch tensor..." << std::endl;
            Tensor batch = MNISTLoader::images_to_batch(train_data.images);
            std::cout << "Batch tensor shape: [";
            for (std::size_t i = 0; i < batch.ndim(); ++i) {
                std::cout << batch.shape()[i];
                if (i < batch.ndim() - 1) std::cout << ", ";
            }
            std::cout << "]" << std::endl;
        }
        
        std::cout << "\nLoading MNIST test data (first 5 samples)..." << std::endl;
        auto test_data = MNISTLoader::load_test(5);
        std::cout << "Loaded " << test_data.count << " test samples" << std::endl;
        
    } catch (const std::exception& e) {
        std::cout << "Error loading MNIST data: " << e.what() << std::endl;
        std::cout << "Please make sure MNIST dataset files are in the data/ directory." << std::endl;
        std::cout << "You can download them from: http://yann.lecun.com/exdb/mnist/" << std::endl;
    }
}

// 演示单张图像推理
void demonstrate_single_image_inference(SimpleMNISTCNN& model, const Tensor& image, int true_label) {
    std::cout << "\n--- Single Image Inference ---" << std::endl;
    
    // 显示图像信息
    std::cout << "True label: " << true_label << std::endl;
    std::cout << "Image shape: [1, " << image.shape()[1] << ", " << image.shape()[2] << "]" << std::endl;
    
    // 添加batch维度: [1, 28, 28] -> [1, 1, 28, 28]
    Tensor batch_input = image.reshape({1, 1, 28, 28});
    
    // 执行推理
    auto start = std::chrono::high_resolution_clock::now();
    Tensor output = model.forward(batch_input);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    // 获取预测结果
    int predicted = model.predict(batch_input);
    
    // 显示结果
    std::cout << "Predicted label: " << predicted << std::endl;
    std::cout << "Inference time: " << duration.count() << " microseconds" << std::endl;
    
    // 显示概率分布
    std::cout << "Class probabilities:" << std::endl;
    for (int i = 0; i < 10; ++i) {
        std::cout << "  " << i << ": " << std::fixed << std::setprecision(4) 
                  << output(0, i) * 100.0f << "%";
        if (i == predicted) std::cout << " <-- predicted";
        if (i == true_label) std::cout << " <-- true";
        std::cout << std::endl;
    }
    
    // 检查是否正确
    if (predicted == true_label) {
        std::cout << "✓ Correct prediction!" << std::endl;
    } else {
        std::cout << "✗ Incorrect prediction!" << std::endl;
    }
}

// 演示批量推理和准确率评估
void demonstrate_batch_inference_and_accuracy() {
    std::cout << "\n=== Batch Inference and Accuracy Evaluation ===" << std::endl;
    
    // 创建模型
    SimpleMNISTCNN model;
    model.print_info();
    
    // 加载测试数据（限制数量以避免内存问题）
    const int TEST_SAMPLES = 100;
    std::cout << "\nLoading " << TEST_SAMPLES << " test samples..." << std::endl;
    
    auto test_data = MNISTLoader::load_test(TEST_SAMPLES);
    std::cout << "Loaded " << test_data.count << " test samples" << std::endl;
    
    // 将图像转换为batch Tensor
    Tensor batch_images = MNISTLoader::images_to_batch(test_data.images);
    std::cout << "Batch tensor shape: [";
    for (std::size_t i = 0; i < batch_images.ndim(); ++i) {
        std::cout << batch_images.shape()[i];
        if (i < batch_images.ndim() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    
    // 执行批量推理
    std::cout << "\nPerforming batch inference..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();
    
    auto predictions = model.predict_batch(batch_images);
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    std::cout << "Batch inference completed in " << duration.count() << " ms" << std::endl;
    
    // 计算准确率
    int correct = 0;
    std::vector<int> incorrect_indices;
    
    for (std::size_t i = 0; i < predictions.size(); ++i) {
        if (predictions[i] == test_data.labels[i]) {
            correct++;
        } else {
            incorrect_indices.push_back(i);
        }
    }
    
    float accuracy = static_cast<float>(correct) / predictions.size() * 100.0f;
    
    // 显示准确率
    std::cout << "\nAccuracy Results:" << std::endl;
    std::cout << "  Correct: " << correct << " / " << predictions.size() << std::endl;
    std::cout << "  Accuracy: " << std::fixed << std::setprecision(2) << accuracy << "%" << std::endl;
    
    // 显示一些错误预测的例子
    if (!incorrect_indices.empty()) {
        std::cout << "\nExamples of incorrect predictions (showing first 3):" << std::endl;
        
        for (int i = 0; i < std::min(3, (int)incorrect_indices.size()); ++i) {
            int idx = incorrect_indices[i];
            std::cout << "\n  Example " << (i+1) << " (index " << idx << "):" << std::endl;
            std::cout << "    True label: " << test_data.labels[idx] << std::endl;
            std::cout << "    Predicted: " << predictions[idx] << std::endl;
            
            // 显示图像
            std::cout << "    Image:" << std::endl;
            MNISTLoader::display_image(test_data.images[idx]);
        }
    }
    
    // 显示单个样本的详细推理（第一个样本）
    if (test_data.count > 0) {
        demonstrate_single_image_inference(model, test_data.images[0], test_data.labels[0]);
    }
}

// 性能基准测试
void run_performance_benchmark() {
    std::cout << "\n=== Performance Benchmark ===" << std::endl;
    
    SimpleMNISTCNN model;
    
    // 创建测试输入
    const int BATCH_SIZE = 32;
    Tensor test_batch({BATCH_SIZE, 1, 28, 28});
    test_batch.random_uniform(0.0f, 1.0f);  // 随机灰度值
    
    // 预热
    std::cout << "Warming up..." << std::endl;
    for (int i = 0; i < 3; ++i) {
        model.forward(test_batch);
    }
    
    // 基准测试
    const int ITERATIONS = 100;
    std::cout << "Running benchmark (" << ITERATIONS << " iterations)..." << std::endl;
    
    auto start = std::chrono::high_resolution_clock::now();
    
    for (int i = 0; i < ITERATIONS; ++i) {
        model.forward(test_batch);
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto total_duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    auto avg_duration = total_duration.count() / static_cast<float>(ITERATIONS);
    
    std::cout << "\nBenchmark Results:" << std::endl;
    std::cout << "  Total time: " << total_duration.count() << " ms" << std::endl;
    std::cout << "  Average time per batch: " << avg_duration << " ms" << std::endl;
    std::cout << "  Average time per sample: " << avg_duration / BATCH_SIZE << " ms" << std::endl;
    std::cout << "  Throughput: " << std::fixed << std::setprecision(1) 
              << (BATCH_SIZE * ITERATIONS * 1000.0f / total_duration.count()) << " samples/second" << std::endl;
}

int main() {
    std::cout << "==========================================" << std::endl;
    std::cout << "MNIST Handwritten Digit Recognition Example" << std::endl;
    std::cout << "==========================================" << std::endl;

    try {
        // 演示MNIST数据集加载
        demonstrate_mnist_loading();
        
        // 演示批量推理和准确率评估
        demonstrate_batch_inference_and_accuracy();
        
        // 运行性能基准测试
        run_performance_benchmark();
        
        std::cout << "\n==========================================" << std::endl;
        std::cout << "Example completed successfully!" << std::endl;
        std::cout << "==========================================" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "\nError: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
