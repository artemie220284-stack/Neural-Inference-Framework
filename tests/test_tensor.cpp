#include "test_utils.hpp"
#include <vector>
#include "../include/core/common.hpp"
using namespace neural_test;

bool test_tensor_creation() {
    TEST_CASE("Tensor Creation");
    
    // 测试空Tensor
    neural::Tensor t1;
    ASSERT(t1.empty(), "Default constructor creates empty tensor");
    
    // 测试指定形状创建
    // neural::Tensor t2({2, 3});
    neural::Tensor t2(Shape{2, 3});
    ASSERT_EQUAL(t2.shape()[0], 2, "First dimension correct");
    ASSERT_EQUAL(t2.shape()[1], 3, "Second dimension correct");
    ASSERT_EQUAL(t2.size(), 6, "Total size correct");
    
    // 测试初始化列表创建
    neural::Tensor t3 = {{1.0f, 2.0f, 3.0f},
                     {4.0f, 5.0f, 6.0f}};
    ASSERT_EQUAL(t3.shape()[0], 2, "2D from initializer list - rows");
    ASSERT_EQUAL(t3.shape()[1], 3, "2D from initializer list - cols");
    ASSERT_NEAR(t3(0, 0), 1.0f, 1e-6, "Element (0,0) correct");
    ASSERT_NEAR(t3(1, 2), 6.0f, 1e-6, "Element (1,2) correct");
    
    // 测试拷贝构造
    neural::Tensor t4 = t3;
    ASSERT_TENSOR_NEAR(t3, t4, 1e-6, "Copy constructor works");
    
    // 测试移动构造
    neural::Tensor t5 = std::move(t3);
    ASSERT_EQUAL(t5.shape()[0], 2, "Move constructor preserves shape");
    ASSERT(t3.empty(), "Moved-from tensor is empty");
    
    return true;
}

bool test_tensor_access() {
    TEST_CASE("Tensor Access");
    
    neural::Tensor t(Shape{2, 3, 4});
    t.fill(0.5f);
    
    // 测试一维访问
    ASSERT_NEAR(t[0], 0.5f, 1e-6, "1D access works");
    
    // 测试多维访问
    t(1, 2, 3) = 3.14f;
    ASSERT_NEAR(t(1, 2, 3), 3.14f, 1e-6, "3D access works");
    
    // 测试边界检查（应该抛出异常）
    try {
        t(2, 0, 0); // 越界访问
        ASSERT(false, "Should have thrown out of bounds exception");
    } catch (const std::exception& e) {  // 改为捕获std::exception
        std::cout << "PASS: Bounds checking works" << std::endl;
    }
    
    return true;
}

bool test_tensor_operations() {
    TEST_CASE("Tensor Operations");
    
    // 测试reshape
    neural::Tensor t1 = create_test_tensor_2d();
    neural::Tensor t2 = t1.reshape({3, 2});
    ASSERT_EQUAL(t2.shape()[0], 3, "Reshape correct dimension 0");
    ASSERT_EQUAL(t2.shape()[1], 2, "Reshape correct dimension 1");
    ASSERT_NEAR(t2(0, 0), 1.0f, 1e-6, "Reshape preserves data (0,0)");
    ASSERT_NEAR(t2(2, 1), 6.0f, 1e-6, "Reshape preserves data (2,1)");
    
    // 测试flatten
    neural::Tensor t3 = t1.flatten();
    ASSERT_EQUAL(t3.ndim(), 1, "Flatten reduces to 1D");
    ASSERT_EQUAL(t3.shape()[0], 6, "Flatten correct size");
    
    // 测试转置（2D）
    neural::Tensor t4 = {{1, 2}, {3, 4}, {5, 6}}; // 3x2
    neural::Tensor t5 = t4.transpose(); // 应该变成2x3
    ASSERT_EQUAL(t5.shape()[0], 2, "Transpose dimension 0");
    ASSERT_EQUAL(t5.shape()[1], 3, "Transpose dimension 1");
    ASSERT_NEAR(t5(0, 0), 1.0f, 1e-6, "Transpose (0,0)");
    ASSERT_NEAR(t5(1, 2), 6.0f, 1e-6, "Transpose (1,2)");
    
    return true;
}

bool test_matrix_multiplication() {
    TEST_CASE("Matrix Multiplication");
    
    // 简单矩阵乘法
    neural::Tensor a = {{1, 2}, {3, 4}}; // 2x2
    neural::Tensor b = {{5, 6}, {7, 8}}; // 2x2
    
    neural::Tensor c = a.matmul(b);
    
    // 手动计算结果：[[1*5+2*7, 1*6+2*8], [3*5+4*7, 3*6+4*8]] = [[19, 22], [43, 50]]
    ASSERT_EQUAL(c.shape()[0], 2, "matmul output shape rows");
    ASSERT_EQUAL(c.shape()[1], 2, "matmul output shape cols");
    ASSERT_NEAR(c(0, 0), 19.0f, 1e-6, "matmul (0,0)");
    ASSERT_NEAR(c(0, 1), 22.0f, 1e-6, "matmul (0,1)");
    ASSERT_NEAR(c(1, 0), 43.0f, 1e-6, "matmul (1,0)");
    ASSERT_NEAR(c(1, 1), 50.0f, 1e-6, "matmul (1,1)");
    
    // 测试维度不匹配的情况
    neural::Tensor d = {{1, 2, 3}}; // 1x3
    // neural::Tensor e = {{4}, {5}, {6}}; // 3x1
    neural::Tensor e(std::initializer_list<std::initializer_list<float>>{{4}, {5}, {6}});
    
    neural::Tensor f = d.matmul(e); // 应该得到1x1矩阵，值为32
    ASSERT_EQUAL(f.shape()[0], 1, "1x3 * 3x1 = 1x1");
    ASSERT_EQUAL(f.shape()[1], 1, "1x3 * 3x1 = 1x1");
    ASSERT_NEAR(f(0, 0), 32.0f, 1e-6, "1*4 + 2*5 + 3*6 = 32");
    
    return true;
}

bool test_elementwise_operations() {
    TEST_CASE("Element-wise Operations");
    
    neural::Tensor a = {{1, 2}, {3, 4}};
    neural::Tensor b = {{5, 6}, {7, 8}};
    
    // 加法
    neural::Tensor c = a + b;
    ASSERT_NEAR(c(0, 0), 6.0f, 1e-6, "Addition (0,0)");
    ASSERT_NEAR(c(1, 1), 12.0f, 1e-6, "Addition (1,1)");
    
    // 减法
    neural::Tensor d = b - a;
    ASSERT_NEAR(d(0, 0), 4.0f, 1e-6, "Subtraction (0,0)");
    ASSERT_NEAR(d(1, 1), 4.0f, 1e-6, "Subtraction (1,1)");
    
    // 乘法
    neural::Tensor e = a * b;
    ASSERT_NEAR(e(0, 0), 5.0f, 1e-6, "Multiplication (0,0)");
    ASSERT_NEAR(e(1, 1), 32.0f, 1e-6, "Multiplication (1,1)");
    
    // 除法
    neural::Tensor f = b / a;
    ASSERT_NEAR(f(0, 0), 5.0f, 1e-6, "Division (0,0)");
    ASSERT_NEAR(f(1, 1), 2.0f, 1e-6, "Division (1,1)");
    
    return true;
}

bool test_activation_functions() {
    TEST_CASE("Activation Functions");
    
    // ReLU测试
    neural::Tensor a = {{-2.0f, -1.0f, 0.0f, 1.0f, 2.0f}};
    neural::Tensor relu = a.relu();
    
    std::vector<float> expected_relu = {0.0f, 0.0f, 0.0f, 1.0f, 2.0f};
    for (std::size_t i = 0; i < relu.size(); ++i) {
        ASSERT_NEAR(relu[i], expected_relu[i], 1e-6, 
                   "ReLU element " + std::to_string(i));
    }
    
    // Softmax测试
    neural::Tensor b = {{1.0f, 2.0f, 3.0f}};
    neural::Tensor softmax = b.softmax();
    
    // 手动计算softmax：exp(1)=2.718, exp(2)=7.389, exp(3)=20.086
    // 总和=30.193，归一化后：[0.090, 0.244, 0.666]
    float sum = softmax.sum();
    ASSERT_NEAR(sum, 1.0f, 1e-4, "Softmax sums to 1");
    ASSERT_NEAR(softmax[0], 0.0900f, 1e-4, "Softmax element 0");
    ASSERT_NEAR(softmax[1], 0.2447f, 1e-4, "Softmax element 1");
    ASSERT_NEAR(softmax[2], 0.6652f, 1e-4, "Softmax element 2");
    
    return true;
}

bool test_serialization() {
    TEST_CASE("Tensor Serialization");
    
    // 创建测试Tensor
    neural::Tensor original({2, 3});
    original.random_uniform(0.0f, 1.0f);
    
    // 保存到文件
    std::string filename = "test_tensor.bin";
    original.save_to_file(filename);
    
    // 从文件加载
    neural::Tensor loaded = neural::Tensor::load_from_file(filename);
    
    // 比较
    ASSERT_TENSOR_NEAR(original, loaded, 1e-6, "Serialization round-trip");
    
    // 清理文件
    std::remove(filename.c_str());
    
    return true;
}

int main() {
    std::cout << "==================================" << std::endl;
    std::cout << "Tensor Class Test Suite" << std::endl;
    std::cout << "==================================" << std::endl;
    
    int passed = 0;
    int total = 0;
    
    // 运行所有测试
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
    
    run_test("Tensor Creation", test_tensor_creation);
    run_test("Tensor Access", test_tensor_access);
    run_test("Tensor Operations", test_tensor_operations);
    run_test("Matrix Multiplication", test_matrix_multiplication);
    run_test("Element-wise Operations", test_elementwise_operations);
    run_test("Activation Functions", test_activation_functions);
    run_test("Serialization", test_serialization);
    
    std::cout << "\n==================================" << std::endl;
    std::cout << "SUMMARY: " << passed << "/" << total << " tests passed" << std::endl;
    std::cout << "==================================" << std::endl;
    
    return (passed == total) ? 0 : 1;
}
