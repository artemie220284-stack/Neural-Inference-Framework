#include "test_utils.hpp"
#include <fstream>

using namespace neural_test;

bool test_linear_creation() {
    TEST_CASE("Linear Layer Creation");
    
    // 创建线性层
    neural::Linear linear(3, 2); // 3个输入特征，2个输出特征
    linear.print_info();
    
    ASSERT_EQUAL(linear.in_features(), 3, "Input features correct");
    ASSERT_EQUAL(linear.out_features(), 2, "Output features correct");
    ASSERT(linear.has_bias(), "Has bias by default");
    
    // 检查权重形状
    const neural::Tensor& weights = linear.weights();
    ASSERT_EQUAL(weights.shape()[0], 2, "Weight shape rows = out_features");
    ASSERT_EQUAL(weights.shape()[1], 3, "Weight shape cols = in_features");
    
    const neural::Tensor& bias = linear.bias();
    ASSERT_EQUAL(bias.shape()[0], 2, "Bias shape = out_features");
    
    return true;
}

bool test_linear_forward() {
    TEST_CASE("Linear Layer Forward Pass");
    
    // 创建线性层并设置特定权重以便测试
    neural::Linear linear(3, 2);
    
    // 手动设置权重和偏置
    neural::Tensor weights = {{0.1f, 0.2f, 0.3f},
                          {0.4f, 0.5f, 0.6f}}; // 2x3
    neural::Tensor bias = {0.1f, 0.2f}; // 2
    linear.set_weights(weights, bias);
    
    // 测试输入：batch_size=2, 每个样本有3个特征
    neural::Tensor input = {{1.0f, 2.0f, 3.0f},  // 样本1
                        {4.0f, 5.0f, 6.0f}}; // 样本2
    
    // 执行前向传播
    neural::Tensor output = linear.forward(input);
    
    // 验证输出形状
    ASSERT_EQUAL(output.shape()[0], 2, "Batch size preserved");
    ASSERT_EQUAL(output.shape()[1], 2, "Output features correct");
    
    // 手动计算结果验证：
    // 样本1: [1,2,3] × [[0.1,0.4], [0.2,0.5], [0.3,0.6]]^T + [0.1,0.2]
    //        = [1*0.1+2*0.2+3*0.3+0.1, 1*0.4+2*0.5+3*0.6+0.2]
    //        = [1.5, 3.4]
    // 样本2: [4,5,6] × ... = [4*0.1+5*0.2+6*0.3+0.1, 4*0.4+5*0.5+6*0.6+0.2]
    //        = [3.7, 8.5]
    
    ASSERT_NEAR(output(0, 0), 1.5f, 1e-6, "Sample 1, output 0");
    ASSERT_NEAR(output(0, 1), 3.4f, 1e-6, "Sample 1, output 1");
    ASSERT_NEAR(output(1, 0), 3.3f, 1e-6, "Sample 2, output 0");
    ASSERT_NEAR(output(1, 1), 7.9f, 1e-6, "Sample 2, output 1");
    
    return true;
}

bool test_linear_no_bias() {
    TEST_CASE("Linear Layer Without Bias");
    
    // 创建无偏置的线性层
    neural::Linear linear(3, 2, false); // 第三个参数false表示不使用偏置
    ASSERT(!linear.has_bias(), "No bias when specified");
    
    // 设置权重
    neural::Tensor weights = {{0.1f, 0.2f, 0.3f},
                          {0.4f, 0.5f, 0.6f}};
    linear.set_weights(weights);
    
    neural::Tensor input = {{1.0f, 2.0f, 3.0f}};
    neural::Tensor output = linear.forward(input);
    
    // 无偏置时：1*0.1+2*0.2+3*0.3 = 1.4, 1*0.4+2*0.5+3*0.6 = 3.2
    ASSERT_NEAR(output(0, 0), 1.4f, 1e-6, "No bias: output 0");
    ASSERT_NEAR(output(0, 1), 3.2f, 1e-6, "No bias: output 1");
    
    return true;
}

bool test_linear_serialization() {
    TEST_CASE("Linear Layer Serialization");
    
    // 创建并配置线性层
    neural::Linear original(3, 2);
    original.set_weights({{0.1f, 0.2f, 0.3f},
                          {0.4f, 0.5f, 0.6f}},
                         {0.1f, 0.2f});
    
    // 序列化到文件
    std::string filename = "test_linear.bin";
    std::ofstream out_file(filename, std::ios::binary);
    original.serialize(out_file);
    out_file.close();
    
    // 从文件反序列化
    std::ifstream in_file(filename, std::ios::binary);
    neural::Linear loaded;
    loaded.deserialize(in_file);
    in_file.close();
    
    // 验证参数
    ASSERT_EQUAL(loaded.in_features(), 3, "Deserialized in_features");
    ASSERT_EQUAL(loaded.out_features(), 2, "Deserialized out_features");
    ASSERT(loaded.has_bias(), "Deserialized has_bias");
    
    // 验证权重和偏置
    const neural::Tensor& weights = loaded.weights();
    const neural::Tensor& bias = loaded.bias();
    
    ASSERT_NEAR(weights(0, 0), 0.1f, 1e-6, "Deserialized weight (0,0)");
    ASSERT_NEAR(weights(1, 2), 0.6f, 1e-6, "Deserialized weight (1,2)");
    ASSERT_NEAR(bias[0], 0.1f, 1e-6, "Deserialized bias[0]");
    ASSERT_NEAR(bias[1], 0.2f, 1e-6, "Deserialized bias[1]");
    
    // 测试前向传播以确保功能完整
    neural::Tensor input = {{1.0f, 2.0f, 3.0f}};
    neural::Tensor output = loaded.forward(input);
    ASSERT_NEAR(output(0, 0), 1.5f, 1e-6, "Deserialized layer forward pass 0");
    ASSERT_NEAR(output(0, 1), 3.4f, 1e-6, "Deserialized layer forward pass 1");
    
    // 清理文件
    std::remove(filename.c_str());
    
    return true;
}

bool test_activation_layers() {
    TEST_CASE("Activation Layers");
    
    // 测试ReLU层
    neural::ReLU relu;
    neural::Tensor input_relu = {{-2.0f, -1.0f, 0.0f, 1.0f, 2.0f}};
    neural::Tensor output_relu = relu.forward(input_relu);
    
    ASSERT_NEAR(output_relu[0], 0.0f, 1e-6, "ReLU negative");
    ASSERT_NEAR(output_relu[3], 1.0f, 1e-6, "ReLU positive");
    ASSERT_NEAR(output_relu[4], 2.0f, 1e-6, "ReLU positive");
    
    // 测试Softmax层
    neural::Softmax softmax;
    neural::Tensor input_softmax = {{1.0f, 2.0f, 3.0f}};
    neural::Tensor output_softmax = softmax.forward(input_softmax);
    
    float sum = output_softmax.sum();
    ASSERT_NEAR(sum, 1.0f, 1e-4, "Softmax sums to 1");
    ASSERT_NEAR(output_softmax[0], 0.0900f, 1e-4, "Softmax element 0");
    
    return true;
}

bool test_layer_factory() {
    TEST_CASE("Layer Factory");
    
    // 测试创建不同类型的层
    auto linear_layer = neural::create_layer(LayerType::LINEAR);
    ASSERT(linear_layer != nullptr, "Linear layer created");
    ASSERT_EQUAL(linear_layer->type(), LayerType::LINEAR, "Correct layer type");
    
    auto relu_layer = neural::create_layer(LayerType::RELU);
    ASSERT(relu_layer != nullptr, "ReLU layer created");
    ASSERT_EQUAL(relu_layer->type(), LayerType::RELU, "Correct layer type");
    
    auto softmax_layer = neural::create_layer(LayerType::SOFTMAX);
    ASSERT(softmax_layer != nullptr, "Softmax layer created");
    ASSERT_EQUAL(softmax_layer->type(), LayerType::SOFTMAX, "Correct layer type");
    
    return true;
}

int main() {
    std::cout << "==================================" << std::endl;
    std::cout << "Linear Layer Test Suite" << std::endl;
    std::cout << "==================================" << std::endl;
    
    int passed = 0;
    int total = 0;
    
    auto run_test = [&](const std::string& name, auto test_func) {
        total++;
        try {
            if (test_func()) {
                passed++;
                std::cout << "\n✓ " << name << " PASSED" << std::endl;
            } else {
                std::cout << "\n✗ " << name << " FAILED" << std::endl;
            }
        } catch (const std::exception& e) {
            std::cout << "\n✗ " << name << " EXCEPTION: " << e.what() << std::endl;
        }
    };
    
    run_test("Linear Creation", test_linear_creation);
    run_test("Linear Forward", test_linear_forward);
    run_test("Linear No Bias", test_linear_no_bias);
    run_test("Linear Serialization", test_linear_serialization);
    run_test("Activation Layers", test_activation_layers);
    run_test("Layer Factory", test_layer_factory);
    
    std::cout << "\n==================================" << std::endl;
    std::cout << "SUMMARY: " << passed << "/" << total << " tests passed" << std::endl;
    std::cout << "==================================" << std::endl;
    
    return (passed == total) ? 0 : 1;
}
