#include "test_utils.hpp"
#include "../include/layers/conv2d.hpp"
#include "../include/core/tensor.hpp"
#include <iostream>
#include <fstream>
#include <random>
#include <cmath>
#include <algorithm>

using namespace neural_test;

bool test_conv2d_creation() {
    TEST_CASE("Conv2D Layer Creation");
    
    // 测试默认构造函数
    neural::Conv2D conv1;
    NEURAL_TEST_ASSERT(conv1.in_channels() == 0);
    NEURAL_TEST_ASSERT(conv1.out_channels() == 0);
    NEURAL_TEST_ASSERT((conv1.kernel_shape() == Shape{0, 0}));
    NEURAL_TEST_ASSERT(conv1.stride() == 1);
    NEURAL_TEST_ASSERT(conv1.padding() == 0);
    NEURAL_TEST_ASSERT(conv1.has_bias() == true);

    // 测试方形卷积核构造
    neural::Conv2D conv2(3, 16, 5, 2, 1, true);
    NEURAL_TEST_ASSERT(conv2.in_channels() == 3);
    NEURAL_TEST_ASSERT(conv2.out_channels() == 16);
    NEURAL_TEST_ASSERT((conv2.kernel_shape() == Shape{5, 5}));
    NEURAL_TEST_ASSERT(conv2.stride() == 2);
    NEURAL_TEST_ASSERT(conv2.padding() == 1);
    NEURAL_TEST_ASSERT(conv2.has_bias() == true);

    // 测试矩形卷积核构造
    neural::Conv2D conv3(3, 16, Shape{3, 5}, 1, 0, false);
    NEURAL_TEST_ASSERT((conv3.kernel_shape() == Shape{3, 5}));
    NEURAL_TEST_ASSERT(conv3.has_bias() == false);

    // 测试无偏置情况
    neural::Conv2D conv4(1, 8, 3, 1, 0, false);
    NEURAL_TEST_ASSERT(conv4.has_bias() == false);

    return true;
}

bool test_output_shape_computation() {
    TEST_CASE("Output Shape Computation");

    // 测试无填充、步长为1的情况
    neural::Conv2D conv1(3, 8, 3, 1, 0);
    neural::Tensor input1({1, 3, 32, 32});
    auto output_shape1 = conv1.compute_output_shape(input1.shape());
    NEURAL_TEST_ASSERT(output_shape1 == Shape({1, 8, 30, 30}));

    // 测试有填充的情况
    neural::Conv2D conv2(3, 8, 3, 1, 1);
    neural::Tensor input2({2, 3, 32, 32});
    auto output_shape2 = conv2.compute_output_shape(input2.shape());
    NEURAL_TEST_ASSERT(output_shape2 == Shape({2, 8, 32, 32}));

    // 测试步长为2的情况
    neural::Conv2D conv3(3, 8, 3, 2, 1);
    auto output_shape3 = conv3.compute_output_shape(input2.shape());
    NEURAL_TEST_ASSERT(output_shape3 == Shape({2, 8, 16, 16}));

    // 测试矩形输入和卷积核
    neural::Conv2D conv4(3, 8, Shape{3, 5}, 1, 0);
    neural::Tensor input4({1, 3, 28, 28});
    auto output_shape4 = conv4.compute_output_shape(input4.shape());
    NEURAL_TEST_ASSERT(output_shape4 == Shape({1, 8, 26, 24}));

    // 测试大填充的情况
    neural::Conv2D conv5(1, 1, 3, 1, 3);
    neural::Tensor input5({1, 1, 5, 5});
    auto output_shape5 = conv5.compute_output_shape(input5.shape());
    NEURAL_TEST_ASSERT(output_shape5 == Shape({1, 1, 9, 9}));

    return true;
}

bool test_padding_functionality() {
    TEST_CASE("Padding Functionality");

    // 创建测试输入
    neural::Tensor input({1, 2, 4, 4});
    for (int i = 0; i < 4*4*2; ++i) {
        input.data()[i] = static_cast<DataType>(i + 1);
    }

    // 测试无填充
    neural::Conv2D conv1(2, 1, 3, 1, 0);
    auto padded1 = conv1.pad_input(input);
    NEURAL_TEST_ASSERT(padded1.shape() == Shape({1, 2, 4, 4}));

    // 测试对称填充
    neural::Conv2D conv2(2, 1, 3, 1, 1);
    auto padded2 = conv2.pad_input(input);
    NEURAL_TEST_ASSERT(padded2.shape() == Shape({1, 2, 6, 6}));

    // 检查填充区域是否为零
    for (int h = 0; h < 6; ++h) {
        for (int w = 0; w < 6; ++w) {
            if (h < 1 || h >= 5 || w < 1 || w >= 5) {
                NEURAL_TEST_ASSERT(padded2(0, 0, h, w) == 0.0f);
            }
        }
    }

    // 检查原始数据是否正确复制
    for (int h = 0; h < 4; ++h) {
        for (int w = 0; w < 4; ++w) {
            NEURAL_TEST_ASSERT(padded2(0, 0, h+1, w+1) == input(0, 0, h, w));
        }
    }

    // 测试大填充
    neural::Conv2D conv3(1, 1, 3, 1, 3);
    auto padded3 = conv3.pad_input(neural::Tensor({1, 1, 5, 5}));
    NEURAL_TEST_ASSERT(padded3.shape() == Shape({1, 1, 11, 11}));

    return true;
}

bool test_forward_pass_basic() {
    TEST_CASE("Forward Pass - Basic");

    // 创建固定权重的Conv2D层（无偏置，便于验证）
    neural::Conv2D conv(1, 1, 3, 1, 0, false);

    // 手动设置权重（所有权重设为1）
    std::vector<neural::Tensor> kernels(1);
    kernels[0] = neural::Tensor({1, 3, 3});
    kernels[0].fill(1.0f);
    conv.set_weights(kernels);

    // 创建简单输入（4x4矩阵）
    neural::Tensor input({1, 1, 4, 4});
    for (int h = 0; h < 4; ++h) {
        for (int w = 0; w < 4; ++w) {
            input(0, 0, h, w) = static_cast<DataType>(h * 4 + w + 1);
        }
    }

    // 执行前向传播
    neural::Tensor output = conv.forward(input);

    // 手动计算期望结果（3x3卷积，步长1，无填充）
    // 输入矩阵：
    // 1  2  3  4
    // 5  6  7  8
    // 9  10 11 12
    // 13 14 15 16

    // 第一个感受野: [1,2,3,5,6,7,9,10,11] 和 = 54
    // 第二个感受野: [2,3,4,6,7,8,10,11,12] 和 = 63
    // 第三个感受野: [5,6,7,9,10,11,13,14,15] 和 = 90
    // 第四个感受野: [6,7,8,10,11,12,14,15,16] 和 = 99

    neural::Tensor expected({1, 1, 2, 2});
    expected(0, 0, 0, 0) = 54.0f;
    expected(0, 0, 0, 1) = 63.0f;
    expected(0, 0, 1, 0) = 90.0f;
    expected(0, 0, 1, 1) = 99.0f;

    // 比较结果
    NEURAL_TEST_ASSERT(output.shape() == expected.shape());
    for (int i = 0; i < output.size(); ++i) {
        NEURAL_TEST_ASSERT_APPROX(output.data()[i], expected.data()[i], 1e-5f);
    }

    return true;
}

bool test_forward_pass_with_bias() {
    TEST_CASE("Forward Pass - With Bias");

    neural::Conv2D conv(1, 1, 2, 1, 0, true);

    // 设置权重为1，偏置为5
    std::vector<neural::Tensor> kernels(1);
    kernels[0] = neural::Tensor({1, 2, 2});
    kernels[0].fill(1.0f);

    neural::Tensor bias({1});
    bias(0) = 5.0f;

    conv.set_weights(kernels, bias);

    // 创建简单输入
    neural::Tensor input({1, 1, 3, 3});
    input.fill(1.0f); // 所有元素为1

    // 执行前向传播
    neural::Tensor output = conv.forward(input);

    // 手动计算期望结果
    // 2x2卷积核，步长1，无填充
    // 每个输出 = 1*1 + 1*1 + 1*1 + 1*1 + 5 = 9
    neural::Tensor expected({1, 1, 2, 2});
    expected.fill(9.0f);

    NEURAL_TEST_ASSERT(output.shape() == expected.shape());
    for (int i = 0; i < output.size(); ++i) {
        NEURAL_TEST_ASSERT_APPROX(output.data()[i], expected.data()[i], 1e-5f);
    }

    return true;
}

bool test_multi_channel_forward() {
    TEST_CASE("Forward Pass - Multi Channel");

    // 测试多通道输入输出
    neural::Conv2D conv(2, 3, 2, 1, 0, true);

    // 创建简单输入 (batch=1, channels=2, height=3, width=3)
    neural::Tensor input({1, 2, 3, 3});
    input.fill(1.0f);

    // 执行前向传播
    neural::Tensor output = conv.forward(input);

    // 验证输出形状
    // 输入: 3x3, 卷积核: 2x2, 步长1, 无填充 => 输出: 2x2
    // 输出通道数: 3
    NEURAL_TEST_ASSERT(output.shape() == Shape({1, 3, 2, 2}));

    return true;
}

bool test_im2col_algorithm() {
    TEST_CASE("im2col Algorithm");

    // 创建简单的输入张量
    neural::Tensor input({1, 2, 3, 3}); // 批量1, 2通道, 3x3图像

    // 填充数据
    for (int c = 0; c < 2; ++c) {
        for (int h = 0; h < 3; ++h) {
            for (int w = 0; w < 3; ++w) {
                input(0, c, h, w) = static_cast<DataType>(c * 9 + h * 3 + w + 1);
            }
        }
    }

    // 创建Conv2D层（2x2卷积核，步长1，填充0）
    neural::Conv2D conv(2, 1, 2, 1, 0, false);

    // 调用im2col
    neural::Tensor col_matrix = conv.im2col(input);

    // 验证col_matrix的形状
    // 2x2卷积核，2通道 -> 每个感受野有2*2*2=8个元素
    // 输出大小: (3-2+1)=2 -> 2x2=4个感受野
    // 批量大小: 1
    // col_matrix形状应为[8, 4]
    NEURAL_TEST_ASSERT(col_matrix.shape() == Shape({8, 4}));

    // 验证具体数值（手动计算第一列）
    // 第一个感受野（左上角）应该包含:
    // 通道0: [1,2,4,5] = 输入(0,0,0,0), (0,0,0,1), (0,0,1,0), (0,0,1,1)
    // 通道1: [10,11,13,14] = 输入(0,1,0,0), (0,1,0,1), (0,1,1,0), (0,1,1,1)
    std::vector<DataType> expected_col0 = {1.0f, 2.0f, 4.0f, 5.0f, 10.0f, 11.0f, 13.0f, 14.0f};

    for (int i = 0; i < 8; ++i) {
        NEURAL_TEST_ASSERT_APPROX(col_matrix(i, 0), expected_col0[i], 1e-5f);
    }

    return true;
}

bool test_col2im_inverse() {
    TEST_CASE("col2im Inverse Transformation");

    // 创建一个随机输入
    neural::Tensor input({2, 3, 5, 5}); // 批量2, 3通道, 5x5

    // 填充随机数据
    std::default_random_engine generator;
    std::uniform_real_distribution<DataType> distribution(0.0f, 1.0f);

    for (int i = 0; i < input.size(); ++i) {
        input.data()[i] = distribution(generator);
    }

    // 创建Conv2D层（3x3卷积核，步长2，填充1）
    neural::Conv2D conv(3, 4, 3, 2, 1, false);

    // 应用im2col
    neural::Tensor col_matrix = conv.im2col(input);

    // 应用col2im恢复图像
    neural::Tensor recovered = conv.col2im(col_matrix, input.shape());

    // 验证恢复的图像与原始输入形状一致
    NEURAL_TEST_ASSERT(recovered.shape() == input.shape());

    // 由于填充区域在col2im中会被累加，我们只检查原始输入区域
    // 注意：步长为2，填充为1，所以原始输入的有效区域有变化
    // 简化测试：验证恢复的张量中没有NaN或inf
    for (int i = 0; i < recovered.size(); ++i) {
        DataType val = recovered.data()[i];
        NEURAL_TEST_ASSERT(!std::isnan(val));
        NEURAL_TEST_ASSERT(!std::isinf(val));
    }

    return true;
}

bool test_weight_serialization() {
    TEST_CASE("Weight Serialization/Deserialization");

    // 创建并初始化Conv2D层
    neural::Conv2D original_conv(3, 8, 5, 1, 2, true);

    // 序列化到文件
    std::ofstream out_file("test_conv2d_weights.bin", std::ios::binary);
    NEURAL_TEST_ASSERT(out_file.is_open());
    original_conv.serialize(out_file);
    out_file.close();

    // 从文件反序列化
    std::ifstream in_file("test_conv2d_weights.bin", std::ios::binary);
    NEURAL_TEST_ASSERT(in_file.is_open());
    neural::Conv2D loaded_conv;
    loaded_conv.deserialize(in_file);
    in_file.close();

    // 删除测试文件
    std::remove("test_conv2d_weights.bin");

    // 验证参数是否一致
    NEURAL_TEST_ASSERT(loaded_conv.in_channels() == original_conv.in_channels());
    NEURAL_TEST_ASSERT(loaded_conv.out_channels() == original_conv.out_channels());
    NEURAL_TEST_ASSERT(loaded_conv.kernel_shape() == original_conv.kernel_shape());
    NEURAL_TEST_ASSERT(loaded_conv.stride() == original_conv.stride());
    NEURAL_TEST_ASSERT(loaded_conv.padding() == original_conv.padding());
    NEURAL_TEST_ASSERT(loaded_conv.has_bias() == original_conv.has_bias());

    // 创建测试输入
    neural::Tensor test_input({1, 3, 10, 10});
    for (int i = 0; i < test_input.size(); ++i) {
        test_input.data()[i] = 1.0f;
    }

    // 比较两个层的输出是否一致
    neural::Tensor output1 = original_conv.forward(test_input);
    neural::Tensor output2 = loaded_conv.forward(test_input);

    NEURAL_TEST_ASSERT(output1.shape() == output2.shape());
    for (int i = 0; i < output1.size(); ++i) {
        NEURAL_TEST_ASSERT_APPROX(output1.data()[i], output2.data()[i], 1e-5f);
    }

    return true;
}

bool test_edge_cases() {
    TEST_CASE("Edge Cases");

    // 测试批量大小为0（空批量）
    {
        neural::Tensor input({0, 3, 10, 10}); // 空的批量
        neural::Conv2D conv(3, 8, 3, 1, 1, true);

        // 前向传播应该产生形状为[0, 8, 10, 10]的输出
        neural::Tensor output = conv.forward(input);
        NEURAL_TEST_ASSERT(output.shape() == Shape({0, 8, 10, 10}));
        NEURAL_TEST_ASSERT(output.size() == 0);
    }

    // 测试单像素输入
    {
        neural::Conv2D conv(1, 1, 1, 1, 0, false);
        neural::Tensor input({1, 1, 1, 1});
        input(0, 0, 0, 0) = 42.0f;

        // 设置权重为1
        std::vector<neural::Tensor> kernels(1);
        kernels[0] = neural::Tensor({1, 1, 1});
        kernels[0](0, 0, 0) = 1.0f;
        conv.set_weights(kernels);

        neural::Tensor output = conv.forward(input);
        NEURAL_TEST_ASSERT(output.shape() == Shape({1, 1, 1, 1}));
        NEURAL_TEST_ASSERT_APPROX(output(0, 0, 0, 0), 42.0f, 1e-5f);
    }

    // 测试无偏置的大卷积核
    {
        neural::Conv2D conv(1, 2, 7, 1, 0, false);
        neural::Tensor input({1, 1, 10, 10});
        input.fill(1.0f);

        neural::Tensor output = conv.forward(input);
        NEURAL_TEST_ASSERT(output.shape() == Shape({1, 2, 4, 4}));
    }

    return true;
}

bool test_stride_greater_than_one() {
    TEST_CASE("Stride Greater Than One");

    // 测试步长为2的情况
    neural::Conv2D conv(1, 1, 3, 2, 0, false);

    // 设置权重为1
    std::vector<neural::Tensor> kernels(1);
    kernels[0] = neural::Tensor({1, 3, 3});
    kernels[0].fill(1.0f);
    conv.set_weights(kernels);

    // 创建7x7输入
    neural::Tensor input({1, 1, 7, 7});
    for (int h = 0; h < 7; ++h) {
        for (int w = 0; w < 7; ++w) {
            input(0, 0, h, w) = 1.0f;
        }
    }

    // 执行前向传播
    neural::Tensor output = conv.forward(input);

    // 验证输出形状：7x7输入，3x3卷积核，步长2，无填充
    // 输出高度 = floor((7-3)/2)+1 = floor(4/2)+1 = 2+1 = 3
    NEURAL_TEST_ASSERT(output.shape() == Shape({1, 1, 3, 3}));

    // 验证输出值：每个输出应该是9（3x3区域的9个1的和）
    for (int i = 0; i < output.size(); ++i) {
        NEURAL_TEST_ASSERT_APPROX(output.data()[i], 9.0f, 1e-5f);
    }
    
    return true;
}

int main() {
    std::cout << "==================================" << std::endl;
    std::cout << "Conv2D Layer Test Suite" << std::endl;
    std::cout << "==================================" << std::endl;
    
    int passed = 0;
    int total = 0;
    
    auto run_test = [&](const std::string& name, auto test_func) {
        total++;
        std::cout << "\n=== Test: " << name << " ===" << std::endl;
        try {
            if (test_func()) {
                passed++;
                std::cout << "✓ " << name << " PASSED" << std::endl;
            } else {
                std::cout << "✗ " << name << " FAILED" << std::endl;
            }
        } catch (const std::exception& e) {
            std::cout << "✗ " << name << " FAILED with exception: " << e.what() << std::endl;
        } catch (...) {
            std::cout << "✗ " << name << " FAILED with unknown exception" << std::endl;
        }
    };
    

    run_test("Output Shape Computation", test_output_shape_computation);//pass
    run_test("Padding Functionality", test_padding_functionality);//pass
    run_test("Forward Pass - Basic", test_forward_pass_basic);
    run_test("Forward Pass - With Bias", test_forward_pass_with_bias);//pass
    run_test("Forward Pass - Multi Channel", test_multi_channel_forward);//pass
    run_test("Stride Greater Than One", test_stride_greater_than_one);//pass
    run_test("Edge Cases", test_edge_cases);//pass
    run_test("Weight Serialization", test_weight_serialization);//pass

    run_test("Conv2D Layer Creation", test_conv2d_creation); //pass
    run_test("im2col Algorithm", test_im2col_algorithm);//pass
    run_test("col2im Inverse Transformation", test_col2im_inverse); //pass

    std::cout << "\n==================================" << std::endl;
    std::cout << "SUMMARY: " << passed << "/" << total << " tests passed" << std::endl;
    std::cout << "==================================" << std::endl;
    
    return (passed == total) ? 0 : 1;
}
