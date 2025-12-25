#include "layers/batchnorm.hpp"
#include <cmath>
#include <iostream>
#include "../../include/utils/file_utils.hpp"
namespace neural {

    BatchNorm::BatchNorm()
        : num_features_(0), eps_(1e-5), track_running_stats_(true) {
        // 初始化梯度张量为空张量
        grad_gamma_ = Tensor();
        grad_beta_ = Tensor();
    }

    BatchNorm::BatchNorm(std::size_t num_features, double eps)
        : num_features_(num_features), eps_(eps), track_running_stats_(true) {
        initialize_parameters();
        // 初始化梯度张量，形状与参数相同
        grad_gamma_ = Tensor(Shape{num_features_});
        grad_gamma_.fill(0.0f);
        grad_beta_ = Tensor(Shape{num_features_});
        grad_beta_.fill(0.0f);
    }
void BatchNorm::initialize_parameters() {
    // gamma初始化为1
    gamma_ = Tensor(Shape{num_features_});
    gamma_.fill(1.0f);

    // beta初始化为0
    beta_ = Tensor(Shape{num_features_});
    beta_.fill(0.0f);

    // 运行统计量初始化为0
    running_mean_ = Tensor(Shape{num_features_});
    running_mean_.fill(0.0f);

    running_var_ = Tensor(Shape{num_features_});
    running_var_.fill(1.0f);
}

// Tensor BatchNorm::forward(const Tensor& input) {
//     NEURAL_ASSERT(input.ndim() >= 2, "BatchNorm输入维度必须>=2");
//
//     std::size_t batch_size = input.shape()[0];
//     std::size_t channels = input.shape()[1];
//     NEURAL_ASSERT(channels == num_features_,
//                  "BatchNorm输入通道数不匹配");
//
//     // 计算其他维度的大小（如高度、宽度）
//     std::size_t spatial_size = 1;
//     for (std::size_t i = 2; i < input.ndim(); ++i) {
//         spatial_size *= input.shape()[i];
//     }
//
//     // 创建输出张量
//     Tensor output = input;
//
//     // 在推理模式下，使用运行统计量进行归一化
//     for (std::size_t b = 0; b < batch_size; ++b) {
//         for (std::size_t c = 0; c < channels; ++c) {
//             // 计算均值和方差的偏移索引
//             std::size_t channel_offset = b * channels * spatial_size + c * spatial_size;
//
//             // 使用运行统计量进行归一化
//             float mean = running_mean_(c);
//             float var = running_var_(c);
//             float scale = gamma_(c);
//             float shift = beta_(c);
//
//             // 归一化: (x - mean) / sqrt(var + eps)
//             float norm_factor = 1.0f / std::sqrt(var + eps_);
//
//             for (std::size_t s = 0; s < spatial_size; ++s) {
//                 std::size_t idx = channel_offset + s;
//                 float x = output.data()[idx];
//                 float normalized = (x - mean) * norm_factor;
//                 output.data()[idx] = normalized * scale + shift;
//             }
//         }
//     }
//
//     return output;
// }

void BatchNorm::load_weights(std::ifstream& file) {
    // 读取gamma
    gamma_ = Tensor::load_from_stream(file);

    // 读取beta
    beta_ = Tensor::load_from_stream(file);

    // 读取running_mean
    running_mean_ = Tensor::load_from_stream(file);

    // 读取running_var
    running_var_ = Tensor::load_from_stream(file);

    num_features_ = gamma_.shape()[0];
}

void BatchNorm::set_parameters(const Tensor& gamma, const Tensor& beta,
                              const Tensor& running_mean, const Tensor& running_var) {
    gamma_ = gamma;
    beta_ = beta;
    running_mean_ = running_mean;
    running_var_ = running_var;
    num_features_ = gamma.shape()[0];
}

void BatchNorm::serialize(std::ofstream& file) const {
    // 写入层类型
    FileUtils::write_binary<int>(file, static_cast<int>(LayerType::BATCHNORM));

    // 写入参数
    gamma_.save_to_stream(file);
    beta_.save_to_stream(file);
    running_mean_.save_to_stream(file);
    running_var_.save_to_stream(file);
}

void BatchNorm::deserialize(std::ifstream& file) {
    load_weights(file);
}

void BatchNorm::print_info() const {
    std::cout << "BatchNorm Layer" << std::endl;
    std::cout << "  Num features: " << num_features_ << std::endl;
    std::cout << "  Epsilon: " << eps_ << std::endl;
    std::cout << "  Gamma shape: ";
    for (auto s : gamma_.shape()) std::cout << s << " ";
    std::cout << std::endl;
    std::cout << "  Beta shape: ";
    for (auto s : beta_.shape()) std::cout << s << " ";
    std::cout << std::endl;
}
    std::vector<Tensor> BatchNorm::get_parameters() const {
    std::vector<Tensor> params;
    params.push_back(gamma_);
    params.push_back(beta_);
    return params;
}

//     Tensor last_input_;
//     Tensor last_x_norm_;
//     DataType last_batch_size_;

Tensor BatchNorm::forward(const Tensor& input) {
    NEURAL_ASSERT(input.ndim() >= 2, "BatchNorm输入维度必须>=2");

    std::size_t batch_size = input.shape()[0];
    std::size_t channels = input.shape()[1];
    NEURAL_ASSERT(channels == num_features_,
                 "BatchNorm输入通道数不匹配");

    // 计算其他维度的大小（如高度、宽度）
    std::size_t spatial_size = 1;
    for (std::size_t i = 2; i < input.ndim(); ++i) {
        spatial_size *= input.shape()[i];
    }

    // 保存输入用于反向传播
    last_input_ = input;
    last_batch_size_ = static_cast<DataType>(batch_size * spatial_size);

    // 创建输出张量
    Tensor output = input;

    // 创建归一化后的张量用于反向传播
    last_x_norm_ = Tensor(input.shape());

    // 在推理模式下，使用运行统计量进行归一化
    for (std::size_t b = 0; b < batch_size; ++b) {
        for (std::size_t c = 0; c < channels; ++c) {
            // 计算均值和方差的偏移索引
            std::size_t channel_offset = b * channels * spatial_size + c * spatial_size;

            // 使用运行统计量进行归一化
            float mean = running_mean_(c);
            float var = running_var_(c);
            float scale = gamma_(c);
            float shift = beta_(c);

            // 归一化: (x - mean) / sqrt(var + eps)
            float norm_factor = 1.0f / std::sqrt(var + eps_);

            for (std::size_t s = 0; s < spatial_size; ++s) {
                std::size_t idx = channel_offset + s;
                float x = output.data()[idx];
                float normalized = (x - mean) * norm_factor;
                last_x_norm_.data()[idx] = normalized;  // 保存归一化值
                output.data()[idx] = normalized * scale + shift;
            }
        }
    }

    return output;
}

Tensor BatchNorm::backward(const Tensor& grad_output) {
    NEURAL_ASSERT(!last_input_.empty(), "No forward pass performed");
    NEURAL_ASSERT(grad_output.shape() == last_input_.shape(),
                 "Gradient shape mismatch");

    const std::size_t batch_size = last_input_.shape()[0];
    const std::size_t channels = last_input_.shape()[1];

    // 计算空间维度大小
    std::size_t spatial_size = 1;
    for (std::size_t i = 2; i < last_input_.ndim(); ++i) {
        spatial_size *= last_input_.shape()[i];
    }

    const std::size_t N = batch_size * spatial_size;  // 总样本数
    const DataType inv_N = 1.0f / static_cast<DataType>(N);

    // 初始化梯度输入
    Tensor grad_input(last_input_.shape());
    grad_input.fill(0.0f);

    // 确保梯度张量已正确初始化
    if (grad_gamma_.empty() || grad_gamma_.size() != channels) {
        grad_gamma_ = Tensor(Shape{channels});
        grad_gamma_.fill(0.0f);
    }
    if (grad_beta_.empty() || grad_beta_.size() != channels) {
        grad_beta_ = Tensor(Shape{channels});
        grad_beta_.fill(0.0f);
    }

    // 第一步：计算每个通道的统计量（sum_grad 和 sum_grad_x_norm）
    std::vector<DataType> sum_grad(channels, 0.0f);
    std::vector<DataType> sum_grad_x_norm(channels, 0.0f);

    for (std::size_t c = 0; c < channels; ++c) {
        for (std::size_t b = 0; b < batch_size; ++b) {
            std::size_t base_idx = (b * channels + c) * spatial_size;

            for (std::size_t s = 0; s < spatial_size; ++s) {
                std::size_t idx = base_idx + s;
                DataType grad = grad_output.data()[idx];
                DataType x_norm = last_x_norm_.data()[idx];

                sum_grad[c] += grad;
                sum_grad_x_norm[c] += grad * x_norm;
            }
        }
    }

    // 第二步：计算梯度
#pragma omp parallel for if(channels > 8)
    for (std::size_t c = 0; c < channels; ++c) {
        DataType gamma_val = gamma_(c);
        DataType inv_var = 1.0f / std::sqrt(running_var_(c) + eps_);
        DataType mean_grad = sum_grad[c] * inv_N;
        DataType mean_grad_x_norm = sum_grad_x_norm[c] * inv_N;

        // 计算gamma和beta的梯度
        grad_gamma_(c) = sum_grad_x_norm[c];
        grad_beta_(c) = sum_grad[c];

        // 计算对输入的梯度
        for (std::size_t b = 0; b < batch_size; ++b) {
            std::size_t base_idx = (b * channels + c) * spatial_size;

            for (std::size_t s = 0; s < spatial_size; ++s) {
                std::size_t idx = base_idx + s;

                DataType grad = grad_output.data()[idx];
                DataType x_norm = last_x_norm_.data()[idx];

                // 正确的BatchNorm反向传播公式
                DataType dx = gamma_val * inv_var *
                             (grad - mean_grad - x_norm * mean_grad_x_norm);

                grad_input.data()[idx] = dx;
            }
        }
    }

    return grad_input;
}
    std::vector<Tensor> BatchNorm::get_gradients() const {
    std::vector<Tensor> grads;

    // 检查梯度张量是否为空
    if (grad_gamma_.size() > 0) {
        grads.push_back(grad_gamma_);
    }
    if (grad_beta_.size() > 0) {
        grads.push_back(grad_beta_);
    }

    return grads;
}
void BatchNorm::update_parameters(const std::vector<Tensor>& deltas) {
    // 类似linear.cpp的实现风格
    if (deltas.size() >= 1) {
        const Tensor& gamma_delta = deltas[0];
        for (std::size_t i = 0; i < gamma_.size(); ++i) {
            gamma_.data()[i] += gamma_delta.data()[i];
        }
    }

    if (deltas.size() >= 2) {
        const Tensor& beta_delta = deltas[1];
        for (std::size_t i = 0; i < beta_.size(); ++i) {
            beta_.data()[i] += beta_delta.data()[i];
        }
    }
}
} // namespace neural