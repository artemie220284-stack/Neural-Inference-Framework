#include "../../include/layers/pooling.hpp"
#include <iostream>
#include <algorithm>
#include <limits>

namespace neural {

Pooling::Pooling()
    : pool_type_(PoolType::MAX), pool_size_({0, 0}),
      stride_(1), padding_(0) {}

Pooling::Pooling(PoolType pool_type, const Shape& pool_size,
                 std::size_t stride, std::size_t padding)
    : pool_type_(pool_type), pool_size_(pool_size),
      stride_(stride), padding_(padding) {
    NEURAL_ASSERT(pool_size.size() == 2, "Pool size must be 2D");
    NEURAL_ASSERT(pool_size[0] > 0 && pool_size[1] > 0, "Pool size must be positive");
    NEURAL_ASSERT(stride > 0, "Stride must be positive");
}

Tensor Pooling::forward(const Tensor& input) {
    // 输入形状: [batch, channels, height, width]
    NEURAL_ASSERT(input.ndim() == 4, "Pooling input must be 4D");
    
    std::size_t batch_size = input.shape()[0];
    std::size_t channels = input.shape()[1];
    std::size_t in_height = input.shape()[2];
    std::size_t in_width = input.shape()[3];
    
    // 计算输出形状
    Shape output_shape = compute_output_shape(input.shape());
    std::size_t out_height = output_shape[2];
    std::size_t out_width = output_shape[3];
    
    // 填充输入（如果需要）
    Tensor padded_input = pad_input(input);
    
    // 缓存输入用于可能的反向传播
    last_input_ = input;
    
    // 创建输出张量
    Tensor output(output_shape);
    
    // 根据池化类型选择函数
    if (pool_type_ == PoolType::MAX) {
        max_indices_.clear();
        max_indices_.reserve(batch_size * channels * out_height * out_width);
        
        max_pool_forward(padded_input, output, batch_size, channels,
                         in_height, in_width, out_height, out_width);
    } else {
        avg_pool_forward(padded_input, output, batch_size, channels,
                         in_height, in_width, out_height, out_width);
    }
    
    return output;
}

void Pooling::max_pool_forward(const Tensor& input, Tensor& output,
                               std::size_t batch_size, std::size_t channels,
                               std::size_t in_height, std::size_t in_width,
                               std::size_t out_height, std::size_t out_width) {
    for (std::size_t b = 0; b < batch_size; ++b) {
        for (std::size_t c = 0; c < channels; ++c) {
            for (std::size_t oh = 0; oh < out_height; ++oh) {
                for (std::size_t ow = 0; ow < out_width; ++ow) {
                    DataType max_val = std::numeric_limits<DataType>::lowest();
                    std::size_t max_h = 0, max_w = 0;
                    
                    // 在池化窗口内查找最大值
                    for (std::size_t ph = 0; ph < pool_size_[0]; ++ph) {
                        for (std::size_t pw = 0; pw < pool_size_[1]; ++pw) {
                            std::size_t ih = oh * stride_ + ph;
                            std::size_t iw = ow * stride_ + pw;
                            
                            if (padding_ > 0) {
                                // 检查是否在填充区域内
                                if (ih < padding_ || ih >= in_height + padding_ ||
                                    iw < padding_ || iw >= in_width + padding_) {
                                    continue;
                                }
                                ih -= padding_;
                                iw -= padding_;
                            }
                            
                            if (ih < in_height && iw < in_width) {
                                DataType val = input(b, c, ih, iw);
                                if (val > max_val) {
                                    max_val = val;
                                    max_h = ph;
                                    max_w = pw;
                                }
                            }
                        }
                    }
                    
                    output(b, c, oh, ow) = max_val;
                    
                    // 保存最大值的位置（用于反向传播）
                    std::size_t idx = b * channels * out_height * out_width +
                                      c * out_height * out_width +
                                      oh * out_width + ow;
                    std::size_t max_idx = max_h * pool_size_[1] + max_w;
                    if (max_indices_.size() <= idx) {
                        max_indices_.resize(idx + 1);
                    }
                    max_indices_[idx] = max_idx;
                }
            }
        }
    }
}

void Pooling::avg_pool_forward(const Tensor& input, Tensor& output,
                               std::size_t batch_size, std::size_t channels,
                               std::size_t in_height, std::size_t in_width,
                               std::size_t out_height, std::size_t out_width) {
    for (std::size_t b = 0; b < batch_size; ++b) {
        for (std::size_t c = 0; c < channels; ++c) {
            for (std::size_t oh = 0; oh < out_height; ++oh) {
                for (std::size_t ow = 0; ow < out_width; ++ow) {
                    DataType sum = 0.0f;
                    std::size_t count = 0;
                    
                    // 计算池化窗口内的平均值
                    for (std::size_t ph = 0; ph < pool_size_[0]; ++ph) {
                        for (std::size_t pw = 0; pw < pool_size_[1]; ++pw) {
                            std::size_t ih = oh * stride_ + ph;
                            std::size_t iw = ow * stride_ + pw;
                            
                            if (padding_ > 0) {
                                // 检查是否在填充区域内
                                if (ih < padding_ || ih >= in_height + padding_ ||
                                    iw < padding_ || iw >= in_width + padding_) {
                                    continue;
                                }
                                ih -= padding_;
                                iw -= padding_;
                            }
                            
                            if (ih < in_height && iw < in_width) {
                                sum += input(b, c, ih, iw);
                                count++;
                            }
                        }
                    }
                    
                    // 避免除以零
                    if (count > 0) {
                        output(b, c, oh, ow) = sum / static_cast<DataType>(count);
                    } else {
                        output(b, c, oh, ow) = 0.0f;
                    }
                }
            }
        }
    }
}

Shape Pooling::compute_output_shape(const Shape& input_shape) const {
    NEURAL_ASSERT(input_shape.size() == 4, "Input shape must be 4D");
    
    std::size_t in_height = input_shape[2];
    std::size_t in_width = input_shape[3];
    
    std::size_t out_height = (in_height + 2 * padding_ - pool_size_[0]) / stride_ + 1;
    std::size_t out_width = (in_width + 2 * padding_ - pool_size_[1]) / stride_ + 1;
    
    return {input_shape[0], input_shape[1], out_height, out_width};
}

Tensor Pooling::pad_input(const Tensor& input) const {
    if (padding_ == 0) {
        return input;
    }
    
    std::size_t batch_size = input.shape()[0];
    std::size_t channels = input.shape()[1];
    std::size_t height = input.shape()[2];
    std::size_t width = input.shape()[3];
    
    std::size_t padded_height = height + 2 * padding_;
    std::size_t padded_width = width + 2 * padding_;
    
    Tensor padded(Shape{batch_size, channels, padded_height, padded_width});
    padded.fill(0.0f);
    
    // 复制原始数据到填充区域中心
    for (std::size_t b = 0; b < batch_size; ++b) {
        for (std::size_t c = 0; c < channels; ++c) {
            for (std::size_t h = 0; h < height; ++h) {
                for (std::size_t w = 0; w < width; ++w) {
                    padded(b, c, h + padding_, w + padding_) = input(b, c, h, w);
                }
            }
        }
    }
    
    return padded;
}

void Pooling::serialize(std::ofstream& file) const {
    // 写入层类型
    int type = static_cast<int>(LayerType::MAXPOOL);
    file.write(reinterpret_cast<const char*>(&type), sizeof(type));
    
    // 写入池化类型
    int pool_type_int = static_cast<int>(pool_type_);
    file.write(reinterpret_cast<const char*>(&pool_type_int), sizeof(pool_type_int));
    
    // 写入参数
    std::size_t pool_dims = pool_size_.size();
    file.write(reinterpret_cast<const char*>(&pool_dims), sizeof(pool_dims));
    for (auto dim : pool_size_) {
        file.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    }
    
    file.write(reinterpret_cast<const char*>(&stride_), sizeof(stride_));
    file.write(reinterpret_cast<const char*>(&padding_), sizeof(padding_));
}

void Pooling::deserialize(std::ifstream& file) {
    // 读取池化类型
    int pool_type_int;
    file.read(reinterpret_cast<char*>(&pool_type_int), sizeof(pool_type_int));
    pool_type_ = static_cast<PoolType>(pool_type_int);
    
    // 读取参数
    std::size_t pool_dims;
    file.read(reinterpret_cast<char*>(&pool_dims), sizeof(pool_dims));
    pool_size_.resize(pool_dims);
    for (std::size_t i = 0; i < pool_dims; ++i) {
        file.read(reinterpret_cast<char*>(&pool_size_[i]), sizeof(pool_size_[i]));
    }
    
    file.read(reinterpret_cast<char*>(&stride_), sizeof(stride_));
    file.read(reinterpret_cast<char*>(&padding_), sizeof(padding_));
}

std::string Pooling::name() const {
    switch (pool_type_) {
        case PoolType::MAX: return "MaxPool2D";
        case PoolType::AVG: return "AvgPool2D";
        default: return "UnknownPooling";
    }
}

void Pooling::print_info() const {
    std::cout << name() << " Layer:" << std::endl;
    std::cout << "  Pool size: [" << pool_size_[0] << ", " << pool_size_[1] << "]" << std::endl;
    std::cout << "  Stride: " << stride_ << std::endl;
    std::cout << "  Padding: " << padding_ << std::endl;
}

} // namespace neural
