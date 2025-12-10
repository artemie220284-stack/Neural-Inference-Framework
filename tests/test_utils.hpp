#ifndef NEURAL_TEST_UTILS_HPP
#define NEURAL_TEST_UTILS_HPP

#include "../include/neural.h"
#include <iostream>
#include <cmath>
#include <string>
#include <vector>
#include <stdexcept>
#include <sstream>
#include <random>
#include <chrono>
#include "../include/core/tensor.hpp"
#include "../include/core/common.hpp"
#include <initializer_list>
#include <algorithm>
#include <numeric>

namespace neural_test {

// 测试宏定义
#define TEST_CASE(name) \
    std::cout << "\n=== Test: " << name << " ===" << std::endl

#define ASSERT(condition, message) \
    do { \
        if (!(condition)) { \
            std::cerr << "FAIL: " << message << " (at " << __FILE__ << ":" << __LINE__ << ")" << std::endl; \
            return false; \
        } else { \
            std::cout << "PASS: " << message << std::endl; \
        } \
    } while (0)

#define ASSERT_EQUAL(a, b, message) \
    ASSERT((a) == (b), message)

#define ASSERT_NEAR(a, b, epsilon, message) \
    ASSERT(std::abs((a) - (b)) < epsilon, message)

#define ASSERT_TENSOR_NEAR(a, b, epsilon, message) \
    do { \
        if (!a.shape_equal(b)) { \
            std::cerr << "FAIL: " << message << " - Shape mismatch" << std::endl; \
            return false; \
        } \
        bool all_close = true; \
        for (std::size_t i = 0; i < a.size(); ++i) { \
            if (std::abs(a[i] - b[i]) >= epsilon) { \
                std::cerr << "FAIL: " << message << " - Data mismatch at index " << i << ": " << a[i] << " vs " << b[i] << std::endl; \
                all_close = false; \
                break; \
            } \
        } \
        if (all_close) { \
            std::cout << "PASS: " << message << std::endl; \
        } else { \
            return false; \
        } \
    } while (0)
#define NEURAL_TEST_ASSERT(condition) \
do { \
if (!(condition)) { \
std::stringstream ss; \
ss << "Assertion failed at " << __FILE__ << ":" << __LINE__ << ": " << #condition; \
throw std::runtime_error(ss.str()); \
} \
} while (0)

#define NEURAL_TEST_ASSERT_APPROX(a, b, epsilon) \
do { \
if (std::abs((a) - (b)) > epsilon) { \
std::stringstream ss; \
ss << "Approximation failed at " << __FILE__ << ":" << __LINE__ \
<< ": " << a << " != " << b << " (epsilon: " << epsilon << ")"; \
throw std::runtime_error(ss.str()); \
} \
} while (0)

#define NEURAL_TEST_ASSERT_EQUAL(a, b) \
do { \
if ((a) != (b)) { \
std::stringstream ss; \
ss << "Equality assertion failed at " << __FILE__ << ":" << __LINE__ \
<< ": " << #a << " (" << a << ") != " << #b << " (" << b << ")"; \
throw std::runtime_error(ss.str()); \
} \
} while (0)

#define NEURAL_TEST_ASSERT_SHAPE_EQUAL(tensor, expected_shape) \
do { \
auto shape = (tensor).shape(); \
auto expected = (expected_shape); \
if (shape != expected) { \
std::stringstream ss; \
ss << "Shape assertion failed at " << __FILE__ << ":" << __LINE__ << ": ["; \
for (std::size_t i = 0; i < shape.size(); ++i) { \
ss << shape[i]; \
if (i < shape.size() - 1) ss << ", "; \
} \
ss << "] != ["; \
for (std::size_t i = 0; i < expected.size(); ++i) { \
ss << expected[i]; \
if (i < expected.size() - 1) ss << ", "; \
} \
ss << "]"; \
throw std::runtime_error(ss.str()); \
} \
} while (0)
// 生成测试Tensor
neural::Tensor create_test_tensor_2d() {
    // 2x3矩阵
    return neural::Tensor({{1.0f, 2.0f, 3.0f},
                       {4.0f, 5.0f, 6.0f}});
}

neural::Tensor create_test_tensor_3d() {
    // 1x2x3张量
    std::vector<float> data = {1, 2, 3, 4, 5, 6};
    return neural::Tensor({1, 2, 3}, data);
}

neural::Tensor create_test_tensor_4d() {
    // 2x1x2x2张量（模拟batch=2, chaneuralel=1, height=2, width=2）
    std::vector<float> data = {1, 2, 3, 4, 5, 6, 7, 8};
    return neural::Tensor({2, 1, 2, 2}, data);
}
    inline bool approx_equal(float a, float b, float epsilon = 1e-5f) {
    return std::abs(a - b) <= epsilon;
}

    inline bool tensor_equal(const neural::Tensor& a, const neural::Tensor& b, float epsilon = 1e-5f) {
    if (!a.shape_equal(b)) {
        return false;
    }

    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!approx_equal(a.data()[i], b.data()[i], epsilon)) {
            return false;
        }
    }

    return true;
}

    // 创建随机Tensor
    neural::Tensor create_random_tensor(const Shape& shape, float min = -1.0f, float max = 1.0f) {
    neural::Tensor tensor(shape);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(min, max);

    for (std::size_t i = 0; i < tensor.size(); ++i) {
        tensor.data()[i] = dist(gen);
    }

    return tensor;
}

    // 创建特定值的Tensor
    neural::Tensor create_constant_tensor(const Shape& shape, float value) {
    neural::Tensor tensor(shape);
    tensor.fill(value);
    return tensor;
}
// 打印Tensor
void print_tensor(const neural::Tensor& t, const std::string& name = "Tensor") {
    std::cout << name << " shape: [";
    for (std::size_t i = 0; i < t.ndim(); ++i) {
        std::cout << t.shape()[i];
        if (i < t.ndim() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;

    if (t.size() <= 20) {
        std::cout << "Data: ";
        for (std::size_t i = 0; i < t.size(); ++i) {
            std::cout << t[i] << " ";
        }
        std::cout << std::endl;
    }else {
        std::cout << "Data (first 20): ";
        for (std::size_t i = 0; i < std::min(t.size(), std::size_t(20)); ++i) {
            std::cout << t.data()[i] << " ";
        }
        std::cout << "..." << std::endl;
    }
}

    void print_shape(const Shape& shape, const std::string& name = "Shape") {
    std::cout << name << ": [";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        std::cout << shape[i];
        if (i < shape.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
}

    class TestRunner {
public:
    TestRunner(const std::string& suite_name = "") : suite_name_(suite_name) {
        if (!suite_name_.empty()) {
            std::cout << "==================================" << std::endl;
            std::cout << suite_name_ << " Test Suite" << std::endl;
            std::cout << "==================================" << std::endl;
        }
    }

    template<typename Func>
    void run_test(const std::string& test_name, Func test_func) {
        total_++;
        std::cout << "\n=== Test: " << test_name << " ===" << std::endl;

        try {
            if (test_func()) {
                passed_++;
                std::cout << "✓ " << test_name << " PASSED" << std::endl;
            } else {
                std::cout << "✗ " << test_name << " FAILED" << std::endl;
            }
        } catch (const std::exception& e) {
            std::cout << "✗ " << test_name << " FAILED with exception: " << e.what() << std::endl;
        } catch (...) {
            std::cout << "✗ " << test_name << " FAILED with unknown exception" << std::endl;
        }
    }

    void print_summary() const {
        std::cout << "\n==================================" << std::endl;
        std::cout << "SUMMARY: " << passed_ << "/" << total_ << " tests passed" << std::endl;
        std::cout << "==================================" << std::endl;
    }

    int exit_code() const {
        return (passed_ == total_) ? 0 : 1;
    }

private:
    std::string suite_name_;
    int passed_ = 0;
    int total_ = 0;
};

} // namespace neural_test

#endif // NEURAL_TEST_UTILS_HPP
