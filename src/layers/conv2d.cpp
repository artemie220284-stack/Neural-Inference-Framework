#include "../../include/layers/conv2d.hpp"
#include <iostream>
#include <cmath>
#include <algorithm>

namespace neural {

Conv2D::Conv2D()
    : in_channels_(0), out_channels_(0), kernel_shape_({0, 0}),
      stride_(1), padding_(0), use_bias_(true) {}

Conv2D::Conv2D(std::size_t in_channels, std::size_t out_channels,
               std::size_t kernel_size, std::size_t stride,
               std::size_t padding, bool use_bias)
    : in_channels_(in_channels), out_channels_(out_channels),
      kernel_shape_({kernel_size, kernel_size}), stride_(stride),
      padding_(padding), use_bias_(use_bias) {
    std::cout << "Conv2D constructor:" << std::endl;
    std::cout << "  this: " << this << std::endl;
    std::cout << "  kernel_shape_ size: " << kernel_shape_.size() << std::endl;
    std::cout << "  kernels_ size: " << kernels_.size() << std::endl;
    std::cout << "  bias_ empty: " << bias_.empty() << std::endl;
    std::cout << "  last_input_ empty: " << last_input_.empty() << std::endl;
    std::cout << "  last_col_ empty: " << last_col_.empty() << std::endl;
    initialize_weights();
}

Conv2D::Conv2D(std::size_t in_channels, std::size_t out_channels,
               const Shape& kernel_shape, std::size_t stride,
               std::size_t padding, bool use_bias)
    : in_channels_(in_channels), out_channels_(out_channels),
      kernel_shape_(kernel_shape), stride_(stride),
      padding_(padding), use_bias_(use_bias) {
    NEURAL_ASSERT(kernel_shape.size() == 2, "Kernel shape must be 2D");
    initialize_weights();
}

void Conv2D::initialize_weights() {
    // He初始化（适用于ReLU激活函数）
    std::size_t kernel_size = kernel_shape_[0] * kernel_shape_[1];
    DataType scale = std::sqrt(2.0f / (in_channels_ * kernel_size));
    
    // 初始化卷积核
    kernels_.resize(out_channels_);
    for (std::size_t oc = 0; oc < out_channels_; ++oc) {
        kernels_[oc] = Tensor(Shape{in_channels_, kernel_shape_[0], kernel_shape_[1]});
        kernels_[oc].random_normal(0.0f, scale);
    }
    
    // 初始化偏置
    if (use_bias_) {
        bias_ = Tensor(Shape{out_channels_});
        bias_.fill(0.0f);  // 通常初始化为0
    }
}

Tensor Conv2D::forward(const Tensor& input) {
    // 输入形状: [batch, channels, height, width]
    NEURAL_ASSERT(input.ndim() == 4, "Conv2D input must be 4D");
    NEURAL_ASSERT(input.shape()[1] == in_channels_, "Input channel mismatch");
    
    std::size_t batch_size = input.shape()[0];
    std::size_t in_height = input.shape()[2];
    std::size_t in_width = input.shape()[3];
    
    // 计算输出形状
    Shape output_shape = compute_output_shape(input.shape());
    std::size_t out_height = output_shape[2];
    std::size_t out_width = output_shape[3];
    
    // 填充输入（如果需要）
    Tensor padded_input = pad_input(input);
    
    // 缓存输入和col矩阵用于可能的反向传播
    last_input_ = input;
    
    // 创建输出张量
    Tensor output(output_shape);
    
    // 简单实现：直接卷积（未优化）
    // 注意：这个实现效率较低，实际中应该使用im2col算法
    for (std::size_t b = 0; b < batch_size; ++b) {
        for (std::size_t oc = 0; oc < out_channels_; ++oc) {
            for (std::size_t oh = 0; oh < out_height; ++oh) {
                for (std::size_t ow = 0; ow < out_width; ++ow) {
                    DataType sum = 0.0f;
                    
                    // 卷积计算
                    for (std::size_t ic = 0; ic < in_channels_; ++ic) {
                        for (std::size_t kh = 0; kh < kernel_shape_[0]; ++kh) {
                            for (std::size_t kw = 0; kw < kernel_shape_[1]; ++kw) {
                                std::size_t ih = oh * stride_ + kh;
                                std::size_t iw = ow * stride_ + kw;
                                
                                if (padding_ > 0) {
                                    // 在填充区域内跳过
                                    if (ih < padding_ || ih >= in_height + padding_ ||
                                        iw < padding_ || iw >= in_width + padding_) {
                                        continue;
                                    }
                                    ih -= padding_;
                                    iw -= padding_;
                                }
                                
                                if (ih < in_height && iw < in_width) {
                                    sum += input(b, ic, ih, iw) * 
                                           kernels_[oc](ic, kh, kw);
                                }
                            }
                        }
                    }
                    
                    // 添加偏置
                    if (use_bias_) {
                        sum += bias_(oc);
                    }
                    
                    output(b, oc, oh, ow) = sum;
                }
            }
        }
    }
    
    return output;
}

Tensor Conv2D::im2col(const Tensor& input) const {
    // im2col算法实现
    // 将输入图像转换为列矩阵，以便使用矩阵乘法进行卷积
    
    NEURAL_ASSERT(input.ndim() == 4, "im2col input must be 4D");
    
    std::size_t batch_size = input.shape()[0];
    std::size_t channels = input.shape()[1];
    std::size_t height = input.shape()[2];
    std::size_t width = input.shape()[3];
    
    std::size_t out_height = (height + 2 * padding_ - kernel_shape_[0]) / stride_ + 1;
    std::size_t out_width = (width + 2 * padding_ - kernel_shape_[1]) / stride_ + 1;
    
    std::size_t col_height = kernel_shape_[0] * kernel_shape_[1] * channels;
    std::size_t col_width = out_height * out_width * batch_size;
    
    Tensor col_matrix(Shape{col_height, col_width});
    
    // 填充输入（如果需要）
    Tensor padded_input = pad_input(input);
    std::size_t padded_height = height + 2 * padding_;
    std::size_t padded_width = width + 2 * padding_;
    
    // 填充区域已经处理，现在遍历
    for (std::size_t b = 0; b < batch_size; ++b) {
        for (std::size_t oh = 0; oh < out_height; ++oh) {
            for (std::size_t ow = 0; ow < out_width; ++ow) {
                std::size_t col_col = b * out_height * out_width + oh * out_width + ow;
                
                for (std::size_t c = 0; c < channels; ++c) {
                    for (std::size_t kh = 0; kh < kernel_shape_[0]; ++kh) {
                        for (std::size_t kw = 0; kw < kernel_shape_[1]; ++kw) {
                            std::size_t ih = oh * stride_ + kh;
                            std::size_t iw = ow * stride_ + kw;
                            
                            std::size_t col_row = c * kernel_shape_[0] * kernel_shape_[1] +
                                                 kh * kernel_shape_[1] + kw;
                            
                            DataType value = 0.0f;
                            if (ih < padded_height && iw < padded_width) {
                                value = padded_input(b, c, ih, iw);
                            }
                            
                            col_matrix(col_row, col_col) = value;
                        }
                    }
                }
            }
        }
    }
    
    // 缓存col矩阵用于可能的反向传播
    last_col_ = col_matrix;
    
    return col_matrix;
}

Tensor Conv2D::col2im(const Tensor& col_matrix, const Shape& input_shape) const {
    // col2im算法：将列矩阵转换回图像格式
    // 用于反向传播（虽然推理不需要，但保留接口）
    
    NEURAL_ASSERT(col_matrix.ndim() == 2, "col2im input must be 2D");
    NEURAL_ASSERT(input_shape.size() == 4, "Input shape must be 4D");
    
    std::size_t batch_size = input_shape[0];
    std::size_t channels = input_shape[1];
    std::size_t height = input_shape[2];
    std::size_t width = input_shape[3];
    
    std::size_t out_height = (height + 2 * padding_ - kernel_shape_[0]) / stride_ + 1;
    std::size_t out_width = (width + 2 * padding_ - kernel_shape_[1]) / stride_ + 1;
    
    Tensor image(input_shape);
    image.fill(0.0f);
    
    // 计算col矩阵应有的形状
    std::size_t expected_col_height = kernel_shape_[0] * kernel_shape_[1] * channels;
    std::size_t expected_col_width = out_height * out_width * batch_size;
    
    NEURAL_ASSERT(col_matrix.shape()[0] == expected_col_height &&
                  col_matrix.shape()[1] == expected_col_width,
                  "col_matrix shape mismatch");
    
    // 从col_matrix重建图像
    for (std::size_t b = 0; b < batch_size; ++b) {
        for (std::size_t oh = 0; oh < out_height; ++oh) {
            for (std::size_t ow = 0; ow < out_width; ++ow) {
                std::size_t col_col = b * out_height * out_width + oh * out_width + ow;
                
                for (std::size_t c = 0; c < channels; ++c) {
                    for (std::size_t kh = 0; kh < kernel_shape_[0]; ++kh) {
                        for (std::size_t kw = 0; kw < kernel_shape_[1]; ++kw) {
                            std::size_t ih = oh * stride_ + kh - padding_;
                            std::size_t iw = ow * stride_ + kw - padding_;
                            
                            if (ih < height && iw < width && ih >= 0 && iw >= 0) {
                                std::size_t col_row = c * kernel_shape_[0] * kernel_shape_[1] +
                                                     kh * kernel_shape_[1] + kw;
                                
                                image(b, c, ih, iw) += col_matrix(col_row, col_col);
                            }
                        }
                    }
                }
            }
        }
    }
    
    return image;
}

Shape Conv2D::compute_output_shape(const Shape& input_shape) const {
    NEURAL_ASSERT(input_shape.size() == 4, "Input shape must be 4D");

    std::size_t in_height = input_shape[2];
    std::size_t in_width = input_shape[3];

    std::size_t out_height = (in_height + 2 * padding_ - kernel_shape_[0]) / stride_ + 1;
    std::size_t out_width = (in_width + 2 * padding_ - kernel_shape_[1]) / stride_ + 1;

    return {input_shape[0], out_channels_, out_height, out_width};
}

Tensor Conv2D::pad_input(const Tensor& input) const {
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

void Conv2D::load_weights(std::ifstream& file) {
    deserialize(file);
}

void Conv2D::set_weights(const std::vector<Tensor>& kernels, const Tensor& bias) {
    NEURAL_ASSERT(kernels.size() == out_channels_, "Kernel count mismatch");
    
    for (std::size_t i = 0; i < out_channels_; ++i) {
        NEURAL_ASSERT(kernels[i].shape() == Shape({in_channels_, kernel_shape_[0], kernel_shape_[1]}),
                      "Kernel shape mismatch");
        kernels_[i] = kernels[i];
    }
    
    if (use_bias_) {
        NEURAL_ASSERT(bias.shape() == Shape({out_channels_}), "Bias shape mismatch");
        bias_ = bias;
    }
}

void Conv2D::serialize(std::ofstream& file) const {
    // 写入层类型
    int type = static_cast<int>(LayerType::CONV2D);
    file.write(reinterpret_cast<const char*>(&type), sizeof(type));
    
    // 写入参数
    file.write(reinterpret_cast<const char*>(&in_channels_), sizeof(in_channels_));
    file.write(reinterpret_cast<const char*>(&out_channels_), sizeof(out_channels_));
    
    // 写入kernel形状
    std::size_t kernel_dims = kernel_shape_.size();
    file.write(reinterpret_cast<const char*>(&kernel_dims), sizeof(kernel_dims));
    for (auto dim : kernel_shape_) {
        file.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    }
    
    file.write(reinterpret_cast<const char*>(&stride_), sizeof(stride_));
    file.write(reinterpret_cast<const char*>(&padding_), sizeof(padding_));
    file.write(reinterpret_cast<const char*>(&use_bias_), sizeof(use_bias_));
    
    // 写入卷积核权重
    for (const auto& kernel : kernels_) {
        std::size_t kernel_size = kernel.size();
        file.write(reinterpret_cast<const char*>(&kernel_size), sizeof(kernel_size));
        file.write(reinterpret_cast<const char*>(kernel.data()), 
                   kernel_size * sizeof(DataType));
    }
    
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

void Conv2D::deserialize(std::ifstream& file) {
    int layer_type;
    file.read(reinterpret_cast<char*>(&layer_type), sizeof(layer_type));

    // 验证类型是否正确
    if (layer_type != static_cast<int>(LayerType::CONV2D)) {
        throw std::runtime_error("Invalid layer type in file");
    }
    // 读取参数
    file.read(reinterpret_cast<char*>(&in_channels_), sizeof(in_channels_));
    file.read(reinterpret_cast<char*>(&out_channels_), sizeof(out_channels_));
    
    // 读取kernel形状
    std::size_t kernel_dims;
    file.read(reinterpret_cast<char*>(&kernel_dims), sizeof(kernel_dims));
    kernel_shape_.resize(kernel_dims);
    for (std::size_t i = 0; i < kernel_dims; ++i) {
        file.read(reinterpret_cast<char*>(&kernel_shape_[i]), sizeof(kernel_shape_[i]));
    }
    
    file.read(reinterpret_cast<char*>(&stride_), sizeof(stride_));
    file.read(reinterpret_cast<char*>(&padding_), sizeof(padding_));
    file.read(reinterpret_cast<char*>(&use_bias_), sizeof(use_bias_));
    
    // 读取卷积核权重
    kernels_.resize(out_channels_);
    for (std::size_t i = 0; i < out_channels_; ++i) {
        std::size_t kernel_size;
        file.read(reinterpret_cast<char*>(&kernel_size), sizeof(kernel_size));
        
        std::vector<DataType> kernel_data(kernel_size);
        file.read(reinterpret_cast<char*>(kernel_data.data()), 
                  kernel_size * sizeof(DataType));
        
        kernels_[i] = Tensor({in_channels_, kernel_shape_[0], kernel_shape_[1]}, 
                             std::move(kernel_data));
    }
    
    // 读取偏置
    std::size_t bias_size;
    file.read(reinterpret_cast<char*>(&bias_size), sizeof(bias_size));
    if (bias_size > 0) {
        std::vector<DataType> bias_data(bias_size);
        file.read(reinterpret_cast<char*>(bias_data.data()), 
                  bias_size * sizeof(DataType));
        bias_ = Tensor({out_channels_}, std::move(bias_data));
    } else if (use_bias_) {
        bias_ = Tensor(Shape{out_channels_});
        bias_.fill(0.0f);
    }
}

void Conv2D::print_info() const {
    std::cout << "Conv2D Layer:" << std::endl;
    std::cout << "  Input channels: " << in_channels_ << std::endl;
    std::cout << "  Output channels: " << out_channels_ << std::endl;
    std::cout << "  Kernel shape: [" << kernel_shape_[0] << ", " << kernel_shape_[1] << "]" << std::endl;
    std::cout << "  Stride: " << stride_ << std::endl;
    std::cout << "  Padding: " << padding_ << std::endl;
    std::cout << "  Has bias: " << (use_bias_ ? "Yes" : "No") << std::endl;
    
    if (!kernels_.empty()) {
        std::cout << "  Kernel shape per output channel: [" 
                  << in_channels_ << ", " << kernel_shape_[0] << ", " << kernel_shape_[1] << "]" << std::endl;
    }
}

} // namespace neural
