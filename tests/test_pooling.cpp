#include "test_utils.hpp"

namespace neural_test {

bool test_maxpool2d_creation() {
    TEST_CASE("MaxPool2D Creation");
    
    neural::MaxPool2D pool({2, 2}, 2, 1);
    
    ASSERT(pool.pool_size() == Shape({2, 2}), "Pool size should be [2, 2]");
    ASSERT(pool.stride() == 2, "Stride should be 2");
    ASSERT(pool.padding() == 1, "Padding should be 1");
    ASSERT(pool.pool_type() == neural::Pooling::PoolType::MAX, "Should be max pooling");
    
    return true;
}

bool test_maxpool2d_forward() {
    TEST_CASE("MaxPool2D Forward Pass");
    
    // 创建2x2最大池化层
    neural::MaxPool2D pool({2, 2});
    
    // 创建测试输入: 1张图片, 1个通道, 4x4
    neural::Tensor input({1, 1, 4, 4});
    // 填充测试数据
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            input(0, 0, i, j) = static_cast<float>(i * 4 + j + 1);
        }
    }
    
    std::cout << "Input tensor:" << std::endl;
    print_tensor(input, "Input");
    
    // 前向传播
    neural::Tensor output = pool.forward(input);
    
    std::cout << "Output tensor:" << std::endl;
    print_tensor(output, "Output");
    
    // 检查输出形状
    ASSERT(output.shape() == Shape({1, 1, 2, 2}), "Output shape should be [1, 1, 2, 2]");
    
    // 检查输出值
    // 期望的输出（2x2最大池化）:
    // 区域1: max(1,2,5,6) = 6
    // 区域2: max(3,4,7,8) = 8
    // 区域3: max(9,10,13,14) = 14
    // 区域4: max(11,12,15,16) = 16
    ASSERT_EQUAL(output(0, 0, 0, 0), 6.0f, "First element should be 6");
    ASSERT_EQUAL(output(0, 0, 0, 1), 8.0f, "Second element should be 8");
    ASSERT_EQUAL(output(0, 0, 1, 0), 14.0f, "Third element should be 14");
    ASSERT_EQUAL(output(0, 0, 1, 1), 16.0f, "Fourth element should be 16");
    
    return true;
}

bool test_avgpool2d_forward() {
    TEST_CASE("AvgPool2D Forward Pass");
    
    // 创建2x2平均池化层
    neural::AvgPool2D pool({2, 2});
    
    // 创建测试输入
    neural::Tensor input({1, 1, 4, 4});
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            input(0, 0, i, j) = 1.0f;  // 所有值为1
        }
    }
    
    // 前向传播
    neural::Tensor output = pool.forward(input);
    
    // 检查输出形状
    ASSERT(output.shape() == Shape({1, 1, 2, 2}), "Output shape should be [1, 1, 2, 2]");
    
    // 检查输出值（所有输出应为1.0）
    for (std::size_t i = 0; i < output.size(); ++i) {
        ASSERT_NEAR(output[i], 1.0f, 1e-6f, "All values should be 1.0");
    }
    
    return true;
}

bool test_pooling_with_padding() {
    TEST_CASE("Pooling with Padding");
    
    // 创建带填充的最大池化层
    neural::MaxPool2D pool({2, 2}, 2, 1);
    
    // 创建测试输入: 2x2矩阵
    neural::Tensor input({1, 1, 2, 2});
    input(0, 0, 0, 0) = 1.0f;
    input(0, 0, 0, 1) = 2.0f;
    input(0, 0, 1, 0) = 3.0f;
    input(0, 0, 1, 1) = 4.0f;
    
    std::cout << "Input (2x2):" << std::endl;
    print_tensor(input, "Input");
    
    // 前向传播
    neural::Tensor output = pool.forward(input);
    
    std::cout << "Output:" << std::endl;
    print_tensor(output, "Output");
    
    // 输出形状应该还是2x2（填充后池化）
    ASSERT(output.shape() == Shape({1, 1, 2, 2}), "Output shape should be [1, 1, 2, 2]");
    
    return true;
}

bool test_pooling_compute_output_shape() {
    TEST_CASE("Pooling Compute Output Shape");
    
    neural::MaxPool2D pool({3, 3}, 2, 1);
    
    // 测试不同输入形状
    Shape input1 = {1, 3, 32, 32};
    Shape expected1 = {1, 3, 16, 16};  // ((32 + 2*1 - 3)/2 + 1) = 16
    Shape output1 = pool.compute_output_shape(input1);
    
    ASSERT(output1 == expected1, "Shape computation incorrect for 32x32 input");
    
    Shape input2 = {4, 64, 14, 14};
    Shape expected2 = {4, 64, 7, 7};  // ((14 + 2*1 - 3)/2 + 1) = 7
    Shape output2 = pool.compute_output_shape(input2);
    
    ASSERT(output2 == expected2, "Shape computation incorrect for 14x14 input");
    
    return true;
}

bool test_pooling_serialization() {
    TEST_CASE("Pooling Serialization");
    
    // 创建池化层
    neural::MaxPool2D pool1({3, 3}, 2, 1);
    
    // 序列化到内存
    std::stringstream buffer;
    {
        std::ofstream out("test_pool.bin", std::ios::binary);
        pool1.serialize(out);
        out.close();
    }
    
    // 反序列化
    neural::MaxPool2D pool2;
    {
        std::ifstream in("test_pool.bin", std::ios::binary);
        pool2.deserialize(in);
        in.close();
    }
    
    // 验证参数
    ASSERT(pool2.pool_size() == Shape({3, 3}), "Pool size should be preserved");
    ASSERT(pool2.stride() == 2, "Stride should be preserved");
    ASSERT(pool2.padding() == 1, "Padding should be preserved");
    
    // 清理临时文件
    std::remove("test_pool.bin");
    
    return true;
}

bool test_pooling_batch_processing() {
    TEST_CASE("Pooling Batch Processing");
    
    neural::MaxPool2D pool({2, 2});
    
    // 创建批量输入: 2张图片, 2个通道, 4x4
    neural::Tensor input({2, 2, 4, 4});
    input.fill(2.0f);
    
    // 前向传播
    neural::Tensor output = pool.forward(input);
    
    // 检查输出形状
    ASSERT(output.shape() == Shape({2, 2, 2, 2}), "Output shape should be [2, 2, 2, 2]");
    
    // 检查所有输出值应为2.0
    for (std::size_t i = 0; i < output.size(); ++i) {
        ASSERT_NEAR(output[i], 2.0f, 1e-6f, "All values should be 2.0");
    }
    
    return true;
}

} // namespace neural_test

int main() {
    neural_test::TestRunner runner("Pooling Layer Tests");
    
    runner.run_test("MaxPool2D Creation", neural_test::test_maxpool2d_creation);
    runner.run_test("MaxPool2D Forward Pass", neural_test::test_maxpool2d_forward);
    runner.run_test("AvgPool2D Forward Pass", neural_test::test_avgpool2d_forward);
    runner.run_test("Pooling with Padding", neural_test::test_pooling_with_padding);
    runner.run_test("Pooling Compute Output Shape", neural_test::test_pooling_compute_output_shape);
    runner.run_test("Pooling Serialization", neural_test::test_pooling_serialization);
    runner.run_test("Pooling Batch Processing", neural_test::test_pooling_batch_processing);
    
    runner.print_summary();
    return runner.exit_code();
}
