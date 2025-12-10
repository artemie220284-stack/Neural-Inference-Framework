#ifndef NEURAL_H
#define NEURAL_H

// 主头文件，包含整个框架的所有组件

// 核心组件
#include "core/common.hpp"
#include "core/tensor.hpp"

// 网络层
#include "layers/layer.hpp"
#include "layers/linear.hpp"
#include "layers/conv2d.hpp"
#include "layers/activation.hpp"
#include "layers/pooling.hpp"

// 模型容器
// #include "model/sequential.hpp"

// 工具类
#include "utils/mnist_loader.hpp"
#include "utils/file_utils.hpp"

// 版本信息
#define NEURAL_VERSION_MAJOR 0
#define NEURAL_VERSION_MINOR 1
#define NEURAL_VERSION_PATCH 0

#define NEURAL_VERSION_STRING "0.1.0"

// 获取版本信息
inline const char* neural_version() {
    return NEURAL_VERSION_STRING;
}

#endif // NEURAL_H
