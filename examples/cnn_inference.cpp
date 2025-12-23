#include "../include/neural.h"
#include "../include/model/cnn.hpp"
#include "../include/backend/mnist_cnn_backend.hpp"
#include <iostream>
#include <chrono>
#include <iomanip>

using namespace neural;

void demonstrate_cnn_inference() {
    std::cout << "\n=== CNN Inference Demo ===" << std::endl;
    
    // 方法1：直接使用CNN模型
    std::cout << "\n1. Using CNN model directly:" << std::endl;
    {
        CNN cnn = CNN::create_mnist_cnn();
        cnn.print_info();
        
        // 创建测试输入
        Tensor input({1, 1, 28, 28});
        input.random_uniform(0.0f, 1.0f);  // 模拟归一化后的图像
        
        std::cout << "\nInput shape: [";
        for (auto dim : input.shape()) std::cout << dim << " ";
        std::cout << "]" << std::endl;
        
        // 执行推理
        auto start = std::chrono::high_resolution_clock::now();
        Tensor output = cnn.forward(input);
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        
        std::cout << "Inference time: " << duration.count() << " microseconds" << std::endl;
        std::cout << "Output shape: [";
        for (auto dim : output.shape()) std::cout << dim << " ";
        std::cout << "]" << std::endl;
        
        // 显示概率分布
        std::cout << "Class probabilities:" << std::endl;
        for (int i = 0; i < 10; ++i) {
            std::cout << "  " << i << ": " << std::fixed << std::setprecision(4) 
                     << output(0, i) * 100.0f << "%" << std::endl;
        }
    }
    
    // 方法2：使用后端系统
    std::cout << "\n2. Using MNIST CNN Backend:" << std::endl;
    {
        MNISTCNNBackend backend;
        
        // 加载MNIST数据
        std::cout << "\nLoading MNIST test data..." << std::endl;
        auto test_data = MNISTLoader::load_test(100);
        
        if (test_data.count == 0) {
            std::cout << "Failed to load MNIST data. Using random data instead." << std::endl;
            
            // 创建模拟数据
            for (int i = 0; i < 10; ++i) {
                Tensor image({1, 28, 28});
                image.random_uniform(0.0f, 1.0f);
                test_data.images.push_back(image);
                test_data.labels.push_back(i);
            }
            test_data.count = 10;
        }
        
        std::cout << "Loaded " << test_data.count << " test samples" << std::endl;
        
        // 批量推理演示
        if (test_data.count >= 10) {
            std::cout << "\nPerforming batch inference on first 10 samples..." << std::endl;
            
            // 准备批量输入
            std::vector<Tensor> batch_images(test_data.images.begin(), 
                                            test_data.images.begin() + 10);
            
            auto start = std::chrono::high_resolution_clock::now();
            auto predictions = backend.predict_batch(backend.preprocess_batch(batch_images));
            auto end = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
            
            std::cout << "Batch inference time: " << duration.count() << " microseconds" << std::endl;
            std::cout << "Average time per sample: " << duration.count() / 10.0f << " microseconds" << std::endl;
            
            // 显示预测结果
            std::cout << "\nPredictions:" << std::endl;
            int correct = 0;
            for (int i = 0; i < 10; ++i) {
                std::cout << "  Sample " << i << ": Predicted=" << predictions[i] 
                         << ", True=" << test_data.labels[i];
                if (predictions[i] == test_data.labels[i]) {
                    std::cout << " ✓";
                    correct++;
                } else {
                    std::cout << " ✗";
                }
                std::cout << std::endl;
            }
            std::cout << "Accuracy: " << correct << "/10 = " 
                     << (correct * 100.0f / 10.0f) << "%" << std::endl;
        }
        
        // 单张图片详细推理
        if (test_data.count > 0) {
            std::cout << "\nDetailed analysis of first sample:" << std::endl;
            
            const auto& image = test_data.images[0];
            int true_label = test_data.labels[0];
            
            // 显示图像
            std::cout << "True label: " << true_label << std::endl;
            MNISTLoader::display_image(image);
            
            // 预测
            int predicted = backend.predict_single(image);
            auto confidences = backend.predict_with_confidence(image);
            
            std::cout << "Predicted: " << predicted << std::endl;
            std::cout << "Confidence distribution:" << std::endl;
            for (int i = 0; i < 10; ++i) {
                std::cout << "  " << i << ": " << std::fixed << std::setprecision(2) 
                         << std::setw(5) << confidences[i] * 100.0f << "%";
                if (i == predicted) std::cout << " <-- predicted";
                if (i == true_label) std::cout << " <-- true";
                std::cout << std::endl;
            }
        }
    }
    
    // 方法3：性能基准测试
    std::cout << "\n3. Performance Benchmark:" << std::endl;
    {
        MNISTCNNBackend backend;
        
        std::cout << "Running benchmark with 1000 random samples..." << std::endl;
        auto metrics = backend.benchmark(1000);
        
        std::cout << "Performance Metrics:" << std::endl;
        std::cout << "  Average inference time: " << std::fixed << std::setprecision(2) 
                 << metrics.avg_inference_time << " ms" << std::endl;
        std::cout << "  FPS: " << std::fixed << std::setprecision(0) 
                 << metrics.fps << " samples/second" << std::endl;
    }
}

void demonstrate_model_serialization() {
    std::cout << "\n=== Model Serialization Demo ===" << std::endl;
    
    // 创建并训练一个简单模型
    std::cout << "Creating a simple CNN model..." << std::endl;
    CNN cnn = CNN::create_mnist_cnn();
    
    // 保存模型
    std::string model_file = "mnist_cnn_demo.bin";
    std::cout << "Saving model to " << model_file << "..." << std::endl;
    
    try {
        cnn.save(model_file);
        std::cout << "Model saved successfully." << std::endl;
        
        // 加载模型
        std::cout << "Loading model from " << model_file << "..." << std::endl;
        CNN loaded_cnn;
        loaded_cnn.load(model_file);
        
        std::cout << "Model loaded successfully." << std::endl;
        
        // 验证模型相同
        Tensor test_input({1, 1, 28, 28});
        test_input.random_uniform(0.0f, 1.0f);
        
        Tensor output1 = cnn.forward(test_input);
        Tensor output2 = loaded_cnn.forward(test_input);
        
        bool match = true;
        for (int i = 0; i < 10; ++i) {
            if (std::abs(output1(0, i) - output2(0, i)) > 1e-5) {
                match = false;
                break;
            }
        }
        
        if (match) {
            std::cout << "✓ Model serialization/deserialization successful!" << std::endl;
        } else {
            std::cout << "✗ Model outputs don't match!" << std::endl;
        }
        
        // 清理
        std::remove(model_file.c_str());
        std::remove((model_file + ".weights").c_str());
        
    } catch (const std::exception& e) {
        std::cout << "Serialization demo skipped: " << e.what() << std::endl;
    }
}

int main() {
    std::cout << "==========================================" << std::endl;
    std::cout << "CNN Inference Framework - Complete Demo" << std::endl;
    std::cout << "==========================================" << std::endl;
    
    try {
        // 演示CNN推理
        demonstrate_cnn_inference();
        
        // 演示模型序列化
        demonstrate_model_serialization();
        
        std::cout << "\n==========================================" << std::endl;
        std::cout << "Demo completed successfully!" << std::endl;
        std::cout << "==========================================" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "\nError: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
