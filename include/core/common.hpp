#ifndef NEURAL_COMMON_HPP
#define NEURAL_COMMON_HPP

#include <cstddef>
#include <vector>
#include <stdexcept>
#include <memory>
#include <iostream>
#include <fstream>
#include <string>

// 类型别名
using Shape = std::vector<std::size_t>;
using DataType = float;

// 异常类
class NeuralException : public std::runtime_error {
public:
    explicit NeuralException(const std::string& msg) : std::runtime_error(msg) {}
};

// 工具宏
#define NEURAL_ASSERT(condition, message) \
    do { \
        if (!(condition)) { \
            throw NeuralException(std::string(__FILE__) + ":" + \
                                 std::to_string(__LINE__) + ": " + (message)); \
        } \
    } while (0)

// 调试宏（可在编译时禁用）
#ifdef NEURAL_DEBUG
    #define NEURAL_LOG(msg) std::cout << "[NEURAL] " << msg << std::endl
#else
    #define NEURAL_LOG(msg)
#endif

// 张量类型枚举（用于序列化）
enum class TensorType {
    FLOAT32 = 0,
    INT32 = 1,
    INT8 = 2
};

// 层类型枚举（用于序列化）
enum class LayerType {
    LINEAR = 0,
    CONV2D = 1,
    RELU = 2,
    SOFTMAX = 3,
    MAXPOOL = 4,
    FLATTEN = 5,
    SIGMOID = 6,
    BATCHNORM = 7,
    DROPOUT = 8
};

#endif // NEURAL_COMMON_HPP
