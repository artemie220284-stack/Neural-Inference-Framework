#include "../../include/layers/activation.hpp"
#include <iostream>
#include <cmath>

namespace neural {

Activation::Activation(LayerType activation_type)
    : activation_type_(activation_type) {}

Tensor Activation::forward(const Tensor& input) {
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
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = 1.0 / (1.0 + std::exp(-result[i]));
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

} // namespace neural
