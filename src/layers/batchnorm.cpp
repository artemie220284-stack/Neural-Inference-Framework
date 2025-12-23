#include "layers/batchnorm.hpp"
#include <cmath>
#include <iostream>
#include "../../include/utils/file_utils.hpp"
namespace neural {

BatchNorm::BatchNorm()
    : num_features_(0), eps_(1e-5), track_running_stats_(true) {}

BatchNorm::BatchNorm(std::size_t num_features, double eps)
    : num_features_(num_features), eps_(eps), track_running_stats_(true) {
    initialize_parameters();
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

    // 创建输出张量
    Tensor output = input;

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
                output.data()[idx] = normalized * scale + shift;
            }
        }
    }

    return output;
}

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

} // namespace neural