#include "test_utils.hpp"
#include "../include/utils/mnist_loader.hpp"
#include "../include/utils/file_utils.hpp"
#include "../include/model/sequential.hpp"
#include "core/common.hpp"
#include "core/tensor.hpp"
#include "layers/layer.hpp"
namespace neural_test {

bool test_simple_sequential_model() {
    TEST_CASE("Simple Sequential Model");
    
    // 创建一个简单的顺序模型
    neural::Sequential model;
    
    // 添加层
    model.add_layer(std::make_unique<neural::Linear>(10, 5));
    model.add_layer(std::make_unique<neural::ReLU>());
    model.add_layer(std::make_unique<neural::Linear>(5, 2));
    model.add_layer(std::make_unique<neural::Softmax>());
    
    // 创建测试输入
    neural::Tensor input({1, 10});
    for (int i = 0; i < 10; ++i) {
        input[0, i] = static_cast<float>(i) / 10.0f;
    }
    
    // 前向传播
    neural::Tensor output = model.forward(input);
    
    // 检查输出
    ASSERT(output.ndim() == 2, "Output should be 2D");
    ASSERT(output.shape()[0] == 1, "Batch size should be 1");
    ASSERT(output.shape()[1] == 2, "Output features should be 2");
    
    // Softmax输出应该在[0,1]范围内且和为1
    DataType sum = output[0, 0] + output[0, 1];
    ASSERT_NEAR(sum, 1.0f, 1e-6f, "Softmax output should sum to 1");
    ASSERT(output[0, 0] >= 0.0f && output[0, 0] <= 1.0f, "Probability should be in [0,1]");
    ASSERT(output[0, 1] >= 0.0f && output[0, 1] <= 1.0f, "Probability should be in [0,1]");
    
    return true;
}

bool test_model_serialization() {
    TEST_CASE("Model Serialization");
    
    // 创建模型1
    neural::Sequential model1;
    model1.add_layer(std::make_unique<neural::Linear>(784, 128));
    model1.add_layer(std::make_unique<neural::ReLU>());
    model1.add_layer(std::make_unique<neural::Linear>(128, 10));
    model1.add_layer(std::make_unique<neural::Softmax>());
    
    // 序列化到文件
    std::string filename = "test_model.bin";
    {
        std::ofstream file(filename, std::ios::binary);
        model1.save(file);
        file.close();
    }
    
    // 创建模型2并从文件加载
    neural::Sequential model2;
    {
        std::ifstream file(filename, std::ios::binary);
        model2.load(file);
        file.close();
    }
    
    // 清理临时文件
    std::remove(filename.c_str());
    
    // 检查层数
    ASSERT(model1.layer_count() == model2.layer_count(), "Layer count should match");
    
    return true;
}

bool test_cnn_integration() {
    TEST_CASE("CNN Integration Test");
    
    // 创建一个简单的CNN模型
    neural::Sequential model;
    
    // 卷积层部分
    model.add_layer(std::make_unique<neural::Conv2D>(1, 16, 3, 1, 1));  // 1->16 channels, 3x3 kernel
    model.add_layer(std::make_unique<neural::ReLU>());
    model.add_layer(std::make_unique<neural::MaxPool2D>(Shape{2, 2}, 2));  // 2x2 pooling
    
    model.add_layer(std::make_unique<neural::Conv2D>(16, 32, 3, 1, 1));  // 16->32 channels
    model.add_layer(std::make_unique<neural::ReLU>());
    model.add_layer(std::make_unique<neural::MaxPool2D>(Shape{2, 2}, 2));
    
    // 全连接层部分
    // 在28x28输入上，经过两次2x2池化后，特征图大小为28/4=7x7
    const std::size_t fc_input_size = 32 * 7 * 7;  // channels * height * width
    model.add_layer(std::make_unique<neural::Linear>(fc_input_size, 128));
    model.add_layer(std::make_unique<neural::ReLU>());
    model.add_layer(std::make_unique<neural::Linear>(128, 10));
    model.add_layer(std::make_unique<neural::Softmax>());
    
    // 创建测试输入 (模拟MNIST图像)
    neural::Tensor input({2, 1, 28, 28});  // batch=2, channels=1, 28x28
    input.fill(0.5f);  // 用0.5填充
    
    std::cout << "Input shape: ";
    print_shape(input.shape());
    
    // 前向传播
    neural::Tensor output = model.forward(input);
    
    std::cout << "Output shape: ";
    print_shape(output.shape());
    
    // 检查输出
    ASSERT(output.shape() == Shape({2, 10}), "Output shape should be [2, 10]");
    
    // 检查Softmax属性
    for (std::size_t b = 0; b < 2; ++b) {
        DataType sum = 0.0f;
        for (std::size_t i = 0; i < 10; ++i) {
            sum += output(b, i);
            ASSERT(output(b, i) >= 0.0f && output(b, i) <= 1.0f, 
                   "Probability should be in [0,1]");
        }
        ASSERT_NEAR(sum, 1.0f, 1e-6f, "Probabilities should sum to 1");
    }
    
    return true;
}

bool test_mnist_loader() {
    TEST_CASE("MNIST Loader Test");
    
    try {
        // 注意：需要MNIST数据文件才能运行此测试
        neural::MNISTLoader loader("data/mnist");
        
        // 测试加载训练数据
        auto [train_images, train_labels] = loader.load_train_data();
        
        if (!train_images.empty()) {
            std::cout << "Loaded " << train_images.size() << " training images" << std::endl;
            
            // 检查第一个图像的形状
            const neural::Tensor& first_image = train_images[0];
            ASSERT(first_image.shape() == Shape({1, 28, 28}), 
                   "MNIST images should be 1x28x28");
            
            // 检查标签范围
            ASSERT(train_labels[0] >= 0 && train_labels[0] <= 9,
                   "Label should be between 0 and 9");
            
            // 测试加载测试数据
            auto [test_images, test_labels] = loader.load_test_data();
            std::cout << "Loaded " << test_images.size() << " test images" << std::endl;
        }
        
        return true;
    } catch (const std::exception& e) {
        std::cout << "Note: MNIST test skipped (data not available): " << e.what() << std::endl;
        return true;  // 不是失败，只是跳过
    }
}

bool test_batch_processing() {
    TEST_CASE("Batch Processing Test");
    
    // 创建一个模型
    neural::Sequential model;
    model.add_layer(std::make_unique<neural::Linear>(100, 50));
    model.add_layer(std::make_unique<neural::ReLU>());
    model.add_layer(std::make_unique<neural::Linear>(50, 10));
    
    // 测试不同batch大小
    const std::size_t features = 100;
    
    for (std::size_t batch_size : {1, 2, 4, 8, 16}) {
        neural::Tensor input({batch_size, features});
        input.fill(0.1f);  // 用常数填充
        
        neural::Tensor output = model.forward(input);
        
        // 检查输出形状
        ASSERT(output.shape()[0] == batch_size, "Batch size should be preserved");
        ASSERT(output.shape()[1] == 10, "Output features should be 10");
        
        // 在同一batch内，输出应该相同（因为输入相同）
        if (batch_size > 1) {
            for (std::size_t b = 1; b < batch_size; ++b) {
                for (std::size_t f = 0; f < 10; ++f) {
                    ASSERT_NEAR(output(0, f), output(b, f), 1e-6f,
                               "Output should be same for identical inputs");
                }
            }
        }
    }
    
    return true;
}

bool test_memory_cleanup() {
    TEST_CASE("Memory Cleanup Test");
    
    // 创建大Tensor来测试内存管理
    const std::size_t size = 1024 * 1024;  // 1MB of floats
    Shape shape = {size};
    
    {
        neural::Tensor large_tensor(shape);
        large_tensor.fill(1.0f);
        
        // 做一些操作
        neural::Tensor result = large_tensor + large_tensor;
        result = result.relu();
        
        std::cout << "Created and processed large tensor (" 
                  << (size * sizeof(float) / 1024.0 / 1024.0) 
                  << " MB)" << std::endl;
    }
    
    // Tensor应该在此作用域结束时被销毁
    // 注意：我们无法直接测试内存是否被释放，但如果没有崩溃，说明内存管理正常
    
    return true;
}

bool test_error_handling() {
    TEST_CASE("Error Handling Test");
    
    // 测试形状不匹配错误
    neural::Linear linear(10, 5);
    neural::Tensor wrong_input({2, 8});  // 应该是10个特征
    
    try {
        linear.forward(wrong_input);
        std::cerr << "ERROR: Should have thrown exception for shape mismatch" << std::endl;
        return false;
    } catch (const std::exception& e) {
        std::cout << "Caught expected exception: " << e.what() << std::endl;
    }
    
    // 测试空Tensor
    neural::Tensor empty_tensor;
    neural::ReLU relu;
    
    try {
        relu.forward(empty_tensor);
        std::cerr << "ERROR: Should have thrown exception for empty tensor" << std::endl;
        return false;
    } catch (const std::exception& e) {
        std::cout << "Caught expected exception: " << e.what() << std::endl;
    }
    
    return true;
}

bool test_performance_simple() {
    TEST_CASE("Simple Performance Test");
    
    auto start = std::chrono::high_resolution_clock::now();
    
    // 创建一个中等大小的模型
    neural::Sequential model;
    model.add_layer(std::make_unique<neural::Linear>(784, 256));
    model.add_layer(std::make_unique<neural::ReLU>());
    model.add_layer(std::make_unique<neural::Linear>(256, 128));
    model.add_layer(std::make_unique<neural::ReLU>());
    model.add_layer(std::make_unique<neural::Linear>(128, 10));
    model.add_layer(std::make_unique<neural::Softmax>());
    
    // 处理10个样本
    const std::size_t batch_size = 10;
    neural::Tensor input({batch_size, 784});
    input.random_normal(0.0f, 1.0f);
    
    // 多次运行以获取平均时间
    const int iterations = 100;
    for (int i = 0; i < iterations; ++i) {
        neural::Tensor output = model.forward(input);
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    std::cout << "Processed " << batch_size << " samples " << iterations 
              << " times in " << duration.count() << " ms" << std::endl;
    std::cout << "Average time per batch: " << (duration.count() / static_cast<float>(iterations))
              << " ms" << std::endl;
    
    return true;
}

} // namespace neural_test

int main() {
    neural_test::TestRunner runner("Integration Tests");
    
    runner.run_test("Simple Sequential Model", neural_test::test_simple_sequential_model);
    runner.run_test("Model Serialization", neural_test::test_model_serialization);
    runner.run_test("CNN Integration", neural_test::test_cnn_integration);
    runner.run_test("MNIST Loader", neural_test::test_mnist_loader);
    runner.run_test("Batch Processing", neural_test::test_batch_processing);
    runner.run_test("Memory Cleanup", neural_test::test_memory_cleanup);
    runner.run_test("Error Handling", neural_test::test_error_handling);
    runner.run_test("Performance Simple", neural_test::test_performance_simple);
    
    runner.print_summary();
    return runner.exit_code();
}
