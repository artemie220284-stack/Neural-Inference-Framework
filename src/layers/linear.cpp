#include "../../include/layers/linear.hpp"

#include <cmath>
#include <iostream>

namespace neural {

Linear::Linear() 
    : in_features_(0), out_features_(0), use_bias_(true) {}

Linear::Linear(std::size_t in_features, std::size_t out_features, bool use_bias)
    : in_features_(in_features), out_features_(out_features), use_bias_(use_bias) {
    initialize_weights();
}

void Linear::initialize_weights() {
    // Xavier初始化
    DataType scale = std::sqrt(2.0 / (in_features_ + out_features_));
    
    // 初始化权重
    weights_ = Tensor(Shape{out_features_, in_features_});
    weights_.random_normal(0.0, scale);
    
    // 初始化偏置
    if (use_bias_) {
        bias_ = Tensor(Shape{out_features_});
        bias_.fill(0.0);  // 偏置通常初始化为0
    }
}

Tensor Linear::forward(const Tensor& input) {
    // 输入应该是2D: [batch_size, in_features]
    NEURAL_ASSERT(input.ndim() == 2, "Input must be 2D");
    NEURAL_ASSERT(input.shape()[1] == in_features_, 
                  "Input feature dimension mismatch");
    
    std::size_t batch_size = input.shape()[0];
    
    // 计算 output = input × weight^T + bias
    Tensor output(Shape{batch_size, out_features_});
    
    // 矩阵乘法
    for (std::size_t b = 0; b < batch_size; ++b) {
        for (std::size_t i = 0; i < out_features_; ++i) {
            DataType sum = 0;
            for (std::size_t j = 0; j < in_features_; ++j) {
                sum += input(b, j) * weights_(i, j);
            }
            output(b, i) = sum;
            if (use_bias_) {
                output(b, i) += bias_(i);
            }
        }
    }
    
    return output;
}

void Linear::load_weights(std::ifstream& file) {
    // 反序列化
    deserialize(file);
}

void Linear::set_weights(const Tensor& weights, const Tensor& bias) {
    NEURAL_ASSERT(weights.shape() == Shape({out_features_, in_features_}),
                  "Weight shape mismatch");
    weights_ = weights;
    
    if (use_bias_) {
        NEURAL_ASSERT(bias.shape() == Shape({out_features_}),
                      "Bias shape mismatch");
        bias_ = bias;
    }
}

void Linear::serialize(std::ofstream& file) const {
    // 写入层类型
    int type = static_cast<int>(LayerType::LINEAR);
    file.write(reinterpret_cast<const char*>(&type), sizeof(type));
    
    // 写入参数
    file.write(reinterpret_cast<const char*>(&in_features_), sizeof(in_features_));
    file.write(reinterpret_cast<const char*>(&out_features_), sizeof(out_features_));
    file.write(reinterpret_cast<const char*>(&use_bias_), sizeof(use_bias_));
    
    // 写入权重
    std::size_t weight_size = weights_.size();
    file.write(reinterpret_cast<const char*>(&weight_size), sizeof(weight_size));
    file.write(reinterpret_cast<const char*>(weights_.data()), 
               weight_size * sizeof(DataType));
    
    // 写入偏置
    if (use_bias_) {
        std::size_t bias_size = bias_.size();
        file.write(reinterpret_cast<const char*>(&bias_size), sizeof(bias_size));
        file.write(reinterpret_cast<const char*>(bias_.data()), 
                   bias_size * sizeof(DataType));
    } else {
        std::size_t bias_size = 0;
        file.write(reinterpret_cast<const char*>(&bias_size), sizeof(bias_size));
    }
}

void Linear::deserialize(std::ifstream& file) {
    // 先读取层类型并验证
    int layer_type;
    file.read(reinterpret_cast<char*>(&layer_type), sizeof(layer_type));

    if (layer_type != static_cast<int>(LayerType::LINEAR)) {
        throw std::runtime_error("Invalid layer type in file");
    }
    // 读取参数
    file.read(reinterpret_cast<char*>(&in_features_), sizeof(in_features_));
    file.read(reinterpret_cast<char*>(&out_features_), sizeof(out_features_));
    file.read(reinterpret_cast<char*>(&use_bias_), sizeof(use_bias_));
    
    // 读取权重
    std::size_t weight_size;
    file.read(reinterpret_cast<char*>(&weight_size), sizeof(weight_size));
    std::vector<DataType> weight_data(weight_size);
    file.read(reinterpret_cast<char*>(weight_data.data()), 
              weight_size * sizeof(DataType));
    weights_ = Tensor({out_features_, in_features_}, std::move(weight_data));
    
    // 读取偏置
    std::size_t bias_size;
    file.read(reinterpret_cast<char*>(&bias_size), sizeof(bias_size));
    if (bias_size > 0) {
        std::vector<DataType> bias_data(bias_size);
        file.read(reinterpret_cast<char*>(bias_data.data()), 
                  bias_size * sizeof(DataType));
        bias_ = Tensor({out_features_}, std::move(bias_data));
    } else if (use_bias_) {
        // 如果没有偏置数据但需要偏置，初始化为0
        bias_ = Tensor(Shape{out_features_});
        bias_.fill(0.0);
    }
}

void Linear::print_info() const {
    std::cout << "Linear Layer:" << std::endl;
    std::cout << "  Input features: " << in_features_ << std::endl;
    std::cout << "  Output features: " << out_features_ << std::endl;
    std::cout << "  Has bias: " << (use_bias_ ? "Yes" : "No") << std::endl;
    std::cout << "  Weight shape: [" << out_features_ << ", " << in_features_ << "]" << std::endl;
    if (use_bias_) {
        std::cout << "  Bias shape: [" << out_features_ << "]" << std::endl;
    }
}

} // namespace neural
