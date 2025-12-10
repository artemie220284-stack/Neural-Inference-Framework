#include "test_utils.hpp"
#include "../include/layers/activation.hpp"
#include "core/common.hpp"
namespace neural_test {

bool test_relu_creation() {
    TEST_CASE("ReLU Creation");
    
    neural::ReLU relu;
    
    ASSERT(relu.type() == LayerType::RELU, "Layer type should be RELU");
    ASSERT(relu.name() == "ReLU", "Layer name should be 'ReLU'");
    
    return true;
}

bool test_relu_forward_positive() {
    TEST_CASE("ReLU Forward (Positive Values)");
    
    neural::ReLU relu;
    
    // 创建包含正值的Tensor
    neural::Tensor input({2, 3});
    for (int i = 0; i < 6; ++i) {
        input[i] = static_cast<float>(i + 1);  // 1, 2, 3, 4, 5, 6
    }
    
    neural::Tensor output = relu.forward(input);
    
    // ReLU应该保留所有正值
    ASSERT_TENSOR_NEAR(output, input, 1e-6f, "ReLU should keep positive values unchanged");
    
    return true;
}

bool test_relu_forward_mixed() {
    TEST_CASE("ReLU Forward (Mixed Values)");
    
    neural::ReLU relu;
    
    // 创建包含正值和负值的Tensor
    neural::Tensor input({2, 3});
    input[0] = -2.0f;
    input[1] = -1.0f;
    input[2] = 0.0f;
    input[3] = 1.0f;
    input[4] = 2.0f;
    input[5] = 3.0f;
    
    neural::Tensor output = relu.forward(input);
    
    // 期望输出
    neural::Tensor expected({2, 3});
    expected[0] = 0.0f;
    expected[1] = 0.0f;
    expected[2] = 0.0f;
    expected[3] = 1.0f;
    expected[4] = 2.0f;
    expected[5] = 3.0f;
    
    ASSERT_TENSOR_NEAR(output, expected, 1e-6f, "ReLU should zero out negative values");
    
    return true;
}

bool test_relu_static_function() {
    TEST_CASE("ReLU Static Function");
    
    neural::Tensor input({1, 4});
    input[0] = -2.0f;
    input[1] = -0.5f;
    input[2] = 0.0f;
    input[3] = 1.5f;
    
    neural::Tensor output1 = neural::Activation::relu(input);
    neural::Tensor output2 = neural::Tensor({1, 4}).relu();
    
    ASSERT_TENSOR_NEAR(output1, output2, 1e-6f, "Static function should match Tensor method");
    
    return true;
}

bool test_softmax_creation() {
    TEST_CASE("Softmax Creation");
    
    neural::Softmax softmax;
    
    ASSERT(softmax.type() == LayerType::SOFTMAX, "Layer type should be SOFTMAX");
    ASSERT(softmax.name() == "Softmax", "Layer name should be 'Softmax'");
    
    return true;
}

bool test_softmax_forward() {
    TEST_CASE("Softmax Forward");
    
    neural::Softmax softmax;
    
    // 创建测试输入
    neural::Tensor input({1, 3});
    input[0] = 1.0f;
    input[1] = 2.0f;
    input[2] = 3.0f;
    
    std::cout << "Input: ";
    for (std::size_t i = 0; i < input.size(); ++i) {
        std::cout << input[i] << " ";
    }
    std::cout << std::endl;
    
    neural::Tensor output = softmax.forward(input);
    
    std::cout << "Softmax output: ";
    for (std::size_t i = 0; i < output.size(); ++i) {
        std::cout << output[i] << " ";
    }
    std::cout << std::endl;
    
    // 检查输出和为1
    DataType sum = 0.0f;
    for (std::size_t i = 0; i < output.size(); ++i) {
        sum += output[i];
    }
    
    ASSERT_NEAR(sum, 1.0f, 1e-6f, "Softmax output should sum to 1");
    
    // 检查顺序（更大的输入应该有更大的概率）
    ASSERT(output[0] < output[1], "Probabilities should respect order");
    ASSERT(output[1] < output[2], "Probabilities should respect order");
    
    return true;
}

bool test_softmax_numerical_stability() {
    TEST_CASE("Softmax Numerical Stability");
    
    // 测试大数值输入（可能造成数值溢出）
    neural::Tensor input1({1, 3});
    input1[0] = 1000.0f;
    input1[1] = 1001.0f;
    input1[2] = 1002.0f;
    
    neural::Tensor output1 = neural::Activation::softmax(input1);
    
    // 检查输出和为1
    DataType sum1 = 0.0f;
    for (std::size_t i = 0; i < output1.size(); ++i) {
        sum1 += output1[i];
        ASSERT(output1[i] > 0.0f, "Softmax should handle large values without overflow");
    }
    
    ASSERT_NEAR(sum1, 1.0f, 1e-6f, "Softmax with large values should sum to 1");
    
    // 测试小数值输入
    neural::Tensor input2({1, 3});
    input2[0] = -1000.0f;
    input2[1] = -1001.0f;
    input2[2] = -1002.0f;
    
    neural::Tensor output2 = neural::Activation::softmax(input2);
    
    DataType sum2 = 0.0f;
    for (std::size_t i = 0; i < output2.size(); ++i) {
        sum2 += output2[i];
        ASSERT(output2[i] > 0.0f, "Softmax should handle small values without underflow");
    }
    
    ASSERT_NEAR(sum2, 1.0f, 1e-6f, "Softmax with small values should sum to 1");
    
    return true;
}

bool test_sigmoid_forward() {
    TEST_CASE("Sigmoid Forward");
    
    neural::Activation sigmoid(LayerType::SIGMOID);
    
    // 创建测试输入
    neural::Tensor input({1, 3});
    input[0] = -2.0f;
    input[1] = 0.0f;
    input[2] = 2.0f;
    
    neural::Tensor output = sigmoid.forward(input);
    
    std::cout << "Sigmoid output: ";
    for (std::size_t i = 0; i < output.size(); ++i) {
        std::cout << output[i] << " ";
    }
    std::cout << std::endl;
    
    // 检查输出范围在(0, 1)内
    for (std::size_t i = 0; i < output.size(); ++i) {
        ASSERT(output[i] > 0.0f && output[i] < 1.0f, "Sigmoid output should be in (0, 1)");
    }
    
    // 检查特定值
    ASSERT_NEAR(output[0], 0.11920292f, 1e-6f, "sigmoid(-2) should be ~0.119");
    ASSERT_NEAR(output[1], 0.5f, 1e-6f, "sigmoid(0) should be 0.5");
    ASSERT_NEAR(output[2], 0.88079708f, 1e-6f, "sigmoid(2) should be ~0.881");
    
    return true;
}

bool test_sigmoid_static_function() {
    TEST_CASE("Sigmoid Static Function");
    
    neural::Tensor input({1, 3});
    input[0] = -1.0f;
    input[1] = 0.0f;
    input[2] = 1.0f;
    
    neural::Tensor output = neural::Activation::sigmoid(input);
    
    // 验证输出
    ASSERT_NEAR(output[0], 0.26894142f, 1e-6f, "sigmoid(-1)");
    ASSERT_NEAR(output[1], 0.5f, 1e-6f, "sigmoid(0)");
    ASSERT_NEAR(output[2], 0.73105858f, 1e-6f, "sigmoid(1)");
    
    return true;
}

bool test_tanh_static_function() {
    TEST_CASE("Tanh Static Function");
    
    neural::Tensor input({1, 3});
    input[0] = -2.0f;
    input[1] = 0.0f;
    input[2] = 2.0f;
    
    neural::Tensor output = neural::Activation::tanh(input);
    
    // 验证输出
    ASSERT_NEAR(output[0], -0.96402758f, 1e-6f, "tanh(-2)");
    ASSERT_NEAR(output[1], 0.0f, 1e-6f, "tanh(0)");
    ASSERT_NEAR(output[2], 0.96402758f, 1e-6f, "tanh(2)");
    
    return true;
}

bool test_activation_serialization() {
    TEST_CASE("Activation Serialization");
    
    // 测试ReLU序列化
    neural::ReLU relu1;
    
    // 序列化到文件
    {
        std::ofstream out("test_relu.bin", std::ios::binary);
        relu1.serialize(out);
        out.close();
    }
    
    // 反序列化
    neural::ReLU relu2;
    {
        std::ifstream in("test_relu.bin", std::ios::binary);
        relu2.deserialize(in);
        in.close();
    }
    
    ASSERT(relu2.type() == LayerType::RELU, "Type should be preserved");
    
    // 测试Softmax序列化
    neural::Softmax softmax1;
    {
        std::ofstream out("test_softmax.bin", std::ios::binary);
        softmax1.serialize(out);
        out.close();
    }
    
    neural::Softmax softmax2;
    {
        std::ifstream in("test_softmax.bin", std::ios::binary);
        softmax2.deserialize(in);
        in.close();
    }
    
    ASSERT(softmax2.type() == LayerType::SOFTMAX, "Type should be preserved");
    
    // 清理临时文件
    std::remove("test_relu.bin");
    std::remove("test_softmax.bin");
    
    return true;
}

bool test_activation_integration() {
    TEST_CASE("Activation Integration with Neural Network");
    
    // 创建一个简单的网络：Linear -> ReLU -> Linear
    neural::Linear linear1(10, 5);
    neural::ReLU relu;
    neural::Linear linear2(5, 2);
    
    // 创建随机输入
    neural::Tensor input({2, 10});  // batch=2, features=10
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(i % 3 - 1);  // 包含负值、0、正值
    }
    
    // 前向传播
    neural::Tensor output1 = linear1.forward(input);
    neural::Tensor output2 = relu.forward(output1);
    neural::Tensor output3 = linear2.forward(output2);
    
    // 检查输出形状
    ASSERT(output3.shape() == Shape({2, 2}), "Final output shape should be [2, 2]");
    
    // 确保ReLU确实将负值归零
    for (std::size_t i = 0; i < output2.size(); ++i) {
        ASSERT(output2[i] >= 0.0f, "ReLU output should be non-negative");
    }
    
    return true;
}

} // namespace neural_test

int main() {
    neural_test::TestRunner runner("Activation Layer Tests");
    
    runner.run_test("ReLU Creation", neural_test::test_relu_creation);
    runner.run_test("ReLU Forward (Positive)", neural_test::test_relu_forward_positive);
    runner.run_test("ReLU Forward (Mixed)", neural_test::test_relu_forward_mixed);
    runner.run_test("ReLU Static Function", neural_test::test_relu_static_function);
    runner.run_test("Softmax Creation", neural_test::test_softmax_creation);
    runner.run_test("Softmax Forward", neural_test::test_softmax_forward);
    runner.run_test("Softmax Numerical Stability", neural_test::test_softmax_numerical_stability);
    runner.run_test("Sigmoid Forward", neural_test::test_sigmoid_forward);
    runner.run_test("Sigmoid Static Function", neural_test::test_sigmoid_static_function);
    runner.run_test("Tanh Static Function", neural_test::test_tanh_static_function);
    runner.run_test("Activation Serialization", neural_test::test_activation_serialization);
    runner.run_test("Activation Integration", neural_test::test_activation_integration);
    
    runner.print_summary();
    return runner.exit_code();
}
