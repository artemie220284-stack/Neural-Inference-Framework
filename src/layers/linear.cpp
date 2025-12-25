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

    const std::size_t batch_size = input.shape()[0];

    // 获取原始数据指针（避免多次operator()调用）
    const float* input_data = input.data();
    const float* weights_data = weights_.data();
    const float* bias_data = use_bias_ ? bias_.data() : nullptr;

    // 创建输出张量
    Tensor output(Shape{batch_size, out_features_});
    float* output_data = output.data();

    // 预计算步长（提高缓存友好性）
    const std::size_t in_stride = in_features_;
    const std::size_t out_stride = out_features_;

    // ============ 优化1：循环展开 + 指针优化 ============
    for (std::size_t b = 0; b < batch_size; ++b) {
        const float* input_row = &input_data[b * in_stride];
        float* output_row = &output_data[b * out_stride];

        // 初始化输出为0或偏置
        if (use_bias_) {
            // 复制偏置到输出
            for (std::size_t i = 0; i < out_features_; ++i) {
                output_row[i] = bias_data[i];
            }
        } else {
            // 清零输出
            for (std::size_t i = 0; i < out_features_; ++i) {
                output_row[i] = 0.0f;
            }
        }

        // 矩阵乘法
        for (std::size_t i = 0; i < out_features_; ++i) {
            const float* weight_row = &weights_data[i * in_stride];
            float sum = 0.0f;

            // ============ 优化2：循环展开4次 ============
            std::size_t j = 0;

            // 展开4次循环（显著减少循环开销）
            for (; j + 3 < in_features_; j += 4) {
                sum += input_row[j] * weight_row[j] +
                       input_row[j+1] * weight_row[j+1] +
                       input_row[j+2] * weight_row[j+2] +
                       input_row[j+3] * weight_row[j+3];
            }

            // 处理剩余元素
            for (; j < in_features_; ++j) {
                sum += input_row[j] * weight_row[j];
            }

            // 累加到输出
            output_row[i] += sum;
        }
    }
    last_input_ = input;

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
    // 反向传播实现
Tensor Linear::backward(const Tensor& grad_output) {
    NEURAL_ASSERT(grad_output.ndim() == 2, "Gradient must be 2D");
    NEURAL_ASSERT(grad_output.shape()[1] == out_features_,
                  "Gradient feature dimension mismatch");

    const std::size_t batch_size = grad_output.shape()[0];

    // 1. 计算对输入的梯度: ∂L/∂X = ∂L/∂Y · W^T
    Tensor grad_input(Shape{batch_size, in_features_});
    grad_input.fill(0.0f);

    // 2. 初始化权重和偏置梯度
    grad_weights_ = Tensor(weights_.shape());
    grad_weights_.fill(0.0f);

    if (use_bias_) {
        grad_bias_ = Tensor(bias_.shape());
        grad_bias_.fill(0.0f);
    }

    const float* grad_data = grad_output.data();
    const float* weight_data = weights_.data();
    const float* last_input_data = last_input_.data();

    // 计算grad_input和累积梯度
    for (std::size_t b = 0; b < batch_size; ++b) {
        const float* grad_row = &grad_data[b * out_features_];
        const float* input_row = &last_input_data[b * in_features_];
        float* grad_input_row = grad_input.data() + b * in_features_;

        // 计算grad_input: grad_input = grad_output * weights^T
        for (std::size_t i = 0; i < in_features_; ++i) {
            float sum = 0.0f;
            for (std::size_t j = 0; j < out_features_; ++j) {
                sum += grad_row[j] * weight_data[j * in_features_ + i];
            }
            grad_input_row[i] = sum;
        }

        // 累积权重梯度: grad_weights += grad_output^T * input
        for (std::size_t j = 0; j < out_features_; ++j) {
            float grad_val = grad_row[j];
            float* weight_grad_row = grad_weights_.data() + j * in_features_;

            for (std::size_t i = 0; i < in_features_; ++i) {
                weight_grad_row[i] += grad_val * input_row[i];
            }

            // 累积偏置梯度
            if (use_bias_) {
                grad_bias_.data()[j] += grad_val;
            }
        }
    }

    // 平均梯度
    float inv_batch_size = 1.0f / batch_size;
    for (std::size_t i = 0; i < grad_weights_.size(); ++i) {
        grad_weights_.data()[i] *= inv_batch_size;
    }

    if (use_bias_) {
        for (std::size_t i = 0; i < grad_bias_.size(); ++i) {
            grad_bias_.data()[i] *= inv_batch_size;
        }
    }

    return grad_input;
}

std::vector<Tensor> Linear::get_gradients() const {
    std::vector<Tensor> grads;
    grads.push_back(grad_weights_);
    if (use_bias_) {
        grads.push_back(grad_bias_);
    }
    return grads;
}

void Linear::update_parameters(const std::vector<Tensor>& deltas) {
    // 应用梯度更新（简化版）
    if (deltas.size() >= 1) {
        const Tensor& weight_delta = deltas[0];
        for (std::size_t i = 0; i < weights_.size(); ++i) {
            weights_.data()[i] += weight_delta.data()[i];
        }
    }

    if (use_bias_ && deltas.size() >= 2) {
        const Tensor& bias_delta = deltas[1];
        for (std::size_t i = 0; i < bias_.size(); ++i) {
            bias_.data()[i] += bias_delta.data()[i];
        }
    }
}

} // namespace neural
