#include "../../include/layers/activation.hpp"
#include <iostream>
#include <cmath>
#include <immintrin.h>
namespace neural {

Activation::Activation(LayerType activation_type)
    : activation_type_(activation_type) {}

Tensor Activation::forward(const Tensor& input) {
    last_input_ = input;
    switch (activation_type_) {
        case LayerType::RELU:
            return relu(input);
        case LayerType::SOFTMAX:
            return softmax(input);
        case LayerType::SIGMOID:
            return sigmoid(input);
        default:
            throw NeuralException("Unsupported activation type");
    }
}

void Activation::serialize(std::ofstream& file) const {
    int type = static_cast<int>(activation_type_);
    file.write(reinterpret_cast<const char*>(&type), sizeof(type));
}

void Activation::deserialize(std::ifstream& file) {
    int type;
    file.read(reinterpret_cast<char*>(&type), sizeof(type));
    activation_type_ = static_cast<LayerType>(type);
}

std::string Activation::name() const {
    switch (activation_type_) {
        case LayerType::RELU: return "ReLU";
        case LayerType::SOFTMAX: return "Softmax";
        default: return "Unknown";
    }
}

void Activation::print_info() const {
    std::cout << "Activation Layer: " << name() << std::endl;
}

Tensor Activation::relu(const Tensor& input) {
    return input.relu();
}

Tensor Activation::softmax(const Tensor& input, int axis) {
    // 数值稳定版本的softmax
    Tensor result = input;
    
    // 找到最大值（防止数值溢出）
    DataType max_val = result.max();
    
    // 减去最大值然后取exp
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = std::exp(result[i] - max_val);
    }
    
    // 计算总和
    DataType sum_exp = result.sum();
    
    // 归一化
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] /= sum_exp;
    }
    
    return result;
}

Tensor Activation::sigmoid(const Tensor& input) {
    Tensor result = input;
    const float* in_data = input.data();
    float* out_data = result.data();
    const std::size_t size = result.size();

    // 快速sigmoid近似：f(x) = x / (1 + |x|)
#pragma omp simd
    for (std::size_t i = 0; i < size; ++i) {
        float x = in_data[i];
        out_data[i] = x / (1.0f + std::abs(x));
    }

    return result;
}

Tensor Activation::tanh(const Tensor& input) {
    Tensor result = input;
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = std::tanh(result[i]);
    }
    return result;
}
    Tensor Activation::backward(const Tensor& grad_output) {
    NEURAL_ASSERT(!last_input_.empty(), "No forward pass performed");
    NEURAL_ASSERT(grad_output.shape() == last_input_.shape(),
                 "Gradient shape mismatch");

    Tensor grad_input(grad_output.shape());

    switch (activation_type_) {
        case LayerType::RELU: {
            // 保持不变
            for (std::size_t i = 0; i < last_input_.size(); ++i) {
                grad_input.data()[i] = (last_input_.data()[i] > 0) ?
                                       grad_output.data()[i] : 0.0f;
            }
            break;
        }
        case LayerType::SOFTMAX: {
            // ❌ 错误：grad_input = grad_output
            // ✅ 正确：对于 Softmax + CrossEntropy，梯度已经在损失层计算过了
            // 所以这里只需传递梯度即可
            grad_input = grad_output;
            // 但为了数值稳定性，可以添加裁剪
            for (std::size_t i = 0; i < grad_input.size(); ++i) {
                if (std::isnan(grad_input.data()[i]) || std::isinf(grad_input.data()[i])) {
                    grad_input.data()[i] = 0.0f;
                }
            }
            break;
        }
        case LayerType::SIGMOID: {
            // 保持不变
            for (std::size_t i = 0; i < last_input_.size(); ++i) {
                DataType x = last_input_.data()[i];
                DataType sigmoid_val = 1.0f / (1.0f + std::exp(-x));
                grad_input.data()[i] = grad_output.data()[i] *
                                      sigmoid_val * (1.0f - sigmoid_val);
            }
            break;
        }
        default:
            throw NeuralException("Unsupported activation type for backward");
    }

    return grad_input;
}
    std::vector<Tensor> Activation::get_gradients() const {
    // 激活函数没有可学习参数
    return {};
}

    void Activation::update_parameters(const std::vector<Tensor>& deltas) {
    // 激活函数没有可学习参数
    // 空实现
}} // namespace neural
