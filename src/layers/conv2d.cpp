// conv2d.cpp - 优化版本
#include "../../include/layers/conv2d.hpp"
#include <iostream>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <chrono>

#ifdef USE_OPENBLAS
extern "C" {
    void sgemm_(const char* transa, const char* transb,
                const int* m, const int* n, const int* k,
                const float* alpha, const float* A, const int* lda,
                const float* B, const int* ldb, const float* beta,
                float* C, const int* ldc);
}
#endif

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
    // 移除调试输出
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

// ==================== 优化的im2col实现 ====================
Tensor Conv2D::im2col(const Tensor& input) const {
    NEURAL_ASSERT(input.ndim() == 4, "im2col input must be 4D");

    const std::size_t batch_size = input.shape()[0];
    const std::size_t channels = input.shape()[1];
    const std::size_t height = input.shape()[2];
    const std::size_t width = input.shape()[3];

    const std::size_t kernel_h = kernel_shape_[0];
    const std::size_t kernel_w = kernel_shape_[1];
    const std::size_t kernel_size = kernel_h * kernel_w;

    // 计算输出尺寸
    const std::size_t out_height = (height + 2 * padding_ - kernel_h) / stride_ + 1;
    const std::size_t out_width = (width + 2 * padding_ - kernel_w) / stride_ + 1;
    const std::size_t out_spatial = out_height * out_width;

    // col矩阵尺寸：[(kernel_h*kernel_w*channels), (batch_size*out_height*out_width)]
    const std::size_t col_height = kernel_size * channels;
    const std::size_t col_width = out_spatial * batch_size;

    Tensor col_matrix(Shape{col_height, col_width});
    const float* input_data = input.data();
    float* col_data = col_matrix.data();

    // 如果有填充，需要先填充输入
    if (padding_ > 0) {
        const std::size_t padded_h = height + 2 * padding_;
        const std::size_t padded_w = width + 2 * padding_;
        std::vector<float> padded_input(batch_size * channels * padded_h * padded_w, 0.0f);

        #ifdef _OPENMP
        #pragma omp parallel for collapse(3) if(batch_size * channels > 4)
        #endif
        for (std::size_t b = 0; b < batch_size; ++b) {
            for (std::size_t c = 0; c < channels; ++c) {
                for (std::size_t h = 0; h < height; ++h) {
                    const std::size_t src_offset = ((b * channels + c) * height + h) * width;
                    const std::size_t dst_offset = ((b * channels + c) * padded_h + (h + padding_)) * padded_w + padding_;
                    std::memcpy(&padded_input[dst_offset],
                               &input_data[src_offset],
                               width * sizeof(float));
                }
            }
        }

        input_data = padded_input.data();

        // 使用填充后的尺寸
        const std::size_t* padded_height = &padded_h;
        const std::size_t* padded_width = &padded_w;

        // 优化的im2col主循环
        #ifdef _OPENMP
        #pragma omp parallel for collapse(2) if(batch_size > 1)
        #endif
        for (std::size_t b = 0; b < batch_size; ++b) {
            for (std::size_t oh = 0; oh < out_height; ++oh) {
                for (std::size_t ow = 0; ow < out_width; ++ow) {
                    const std::size_t col_col = b * out_spatial + oh * out_width + ow;

                    for (std::size_t c = 0; c < channels; ++c) {
                        const std::size_t input_base = (b * channels + c) * (*padded_height * *padded_width);

                        for (std::size_t kh = 0; kh < kernel_h; ++kh) {
                            const std::size_t input_row = (oh * stride_ + kh) * *padded_width;
                            const std::size_t col_row_base = (c * kernel_size + kh * kernel_w) * col_width;

                            for (std::size_t kw = 0; kw < kernel_w; ++kw) {
                                const std::size_t col_row = col_row_base + kw * col_width;
                                const std::size_t input_idx = input_base + input_row + (ow * stride_ + kw);

                                col_data[col_row + col_col] = input_data[input_idx];
                            }
                        }
                    }
                }
            }
        }
    } else {
        // 无填充的情况
        #ifdef _OPENMP
        #pragma omp parallel for collapse(2) if(batch_size > 1)
        #endif
        for (std::size_t b = 0; b < batch_size; ++b) {
            for (std::size_t oh = 0; oh < out_height; ++oh) {
                for (std::size_t ow = 0; ow < out_width; ++ow) {
                    const std::size_t col_col = b * out_spatial + oh * out_width + ow;

                    for (std::size_t c = 0; c < channels; ++c) {
                        const std::size_t input_base = (b * channels + c) * (height * width);

                        for (std::size_t kh = 0; kh < kernel_h; ++kh) {
                            const std::size_t input_row = (oh * stride_ + kh) * width;
                            const std::size_t col_row_base = (c * kernel_size + kh * kernel_w) * col_width;

                            for (std::size_t kw = 0; kw < kernel_w; ++kw) {
                                const std::size_t col_row = col_row_base + kw * col_width;
                                const std::size_t input_idx = input_base + input_row + (ow * stride_ + kw);

                                col_data[col_row + col_col] = input_data[input_idx];
                            }
                        }
                    }
                }
            }
        }
    }

    last_col_ = col_matrix;
    return col_matrix;
}

// ==================== 优化的前向传播 ====================
Tensor Conv2D::forward(const Tensor& input) {
    // 根据是否有OpenBLAS选择实现
    #ifdef USE_OPENBLAS
    return forward_optimized(input);
    #else
    // 小批量时使用优化版本，否则使用原版
    if (input.shape()[0] <= 4 && kernel_shape_[0] <= 3) {
        return forward_naive(input);
    } else {
        return forward_optimized_no_blas(input);
    }
    #endif
}

// ==================== 优化的前向传播（使用OpenBLAS） ====================
Tensor Conv2D::forward_optimized(const Tensor& input) {
    NEURAL_ASSERT(input.ndim() == 4, "Conv2D input must be 4D");
    NEURAL_ASSERT(input.shape()[1] == in_channels_, "Input channel mismatch");

    last_input_ = input;

    const std::size_t batch_size = input.shape()[0];
    const std::size_t height = input.shape()[2];
    const std::size_t width = input.shape()[3];
    const std::size_t kernel_h = kernel_shape_[0];
    const std::size_t kernel_w = kernel_shape_[1];
    const std::size_t kernel_size = kernel_h * kernel_w;

    // 计算输出尺寸
    const std::size_t out_height = (height + 2 * padding_ - kernel_h) / stride_ + 1;
    const std::size_t out_width = (width + 2 * padding_ - kernel_w) / stride_ + 1;
    const std::size_t out_spatial = out_height * out_width;

    // 步骤1: im2col展开输入
    Tensor col_matrix = im2col(input);

    // 步骤2: 准备权重矩阵 [out_channels, in_channels * kernel_size]
    const std::size_t M = out_channels_;                   // 输出通道数
    const std::size_t K = in_channels_ * kernel_size;      // 输入通道 * 核大小
    const std::size_t N = batch_size * out_spatial;        // batch * out_h * out_w

    // 重用现有的kernels_，不需要额外复制
    const float* col_data = col_matrix.data();

    // 步骤3: 矩阵乘法 (GEMM) - 使用OpenBLAS
    Tensor output_matrix(Shape{M, N});
    float* output_data = output_matrix.data();

    #ifdef USE_OPENBLAS
    // 直接使用kernels_的数据，避免复制
    // 注意：我们需要临时展平kernels_
    std::vector<float> weight_flat(M * K);
    #ifdef _OPENMP
    #pragma omp parallel for if(out_channels_ > 8)
    #endif
    for (std::size_t oc = 0; oc < out_channels_; ++oc) {
        const float* kernel_data = kernels_[oc].data();
        float* weight_row = &weight_flat[oc * K];
        std::memcpy(weight_row, kernel_data, K * sizeof(float));
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const int m = static_cast<int>(M);
    const int n = static_cast<int>(N);
    const int k = static_cast<int>(K);
    const int lda = k;
    const int ldb = n;
    const int ldc = n;

    // sgemm计算: C = A * B，其中A=weight_flat, B=col_data
    sgemm_("N", "N", &n, &m, &k,
           &alpha,
           col_data, &ldb,
           weight_flat.data(), &lda,
           &beta,
           output_data, &ldc);
    #endif

    // 步骤4: 添加偏置
    if (use_bias_) {
        #ifdef _OPENMP
        #pragma omp parallel for collapse(2) if(batch_size > 1)
        #endif
        for (std::size_t b = 0; b < batch_size; ++b) {
            for (std::size_t oc = 0; oc < out_channels_; ++oc) {
                const float bias_val = bias_(oc);
                float* output_ptr = &output_data[oc * N + b * out_spatial];

                for (std::size_t i = 0; i < out_spatial; ++i) {
                    output_ptr[i] += bias_val;
                }
            }
        }
    }

    // 步骤5: 重塑为4D输出
    Tensor output(Shape{batch_size, out_channels_, out_height, out_width});
    float* final_output = output.data();

    // 直接复制数据
    std::memcpy(final_output, output_data,
                batch_size * out_channels_ * out_spatial * sizeof(float));

    return output;
}

// ==================== 优化的前向传播（无OpenBLAS） ====================
Tensor Conv2D::forward_optimized_no_blas(const Tensor& input) {
    NEURAL_ASSERT(input.ndim() == 4, "Conv2D input must be 4D");
    NEURAL_ASSERT(input.shape()[1] == in_channels_, "Input channel mismatch");

    const std::size_t batch_size = input.shape()[0];
    const std::size_t height = input.shape()[2];
    const std::size_t width = input.shape()[3];

    // 计算输出尺寸
    Shape output_shape = compute_output_shape(input.shape());
    const std::size_t out_height = output_shape[2];
    const std::size_t out_width = output_shape[3];

    // 预计算偏移量，避免重复计算
    const std::size_t input_stride_c = height * width;
    const std::size_t input_stride_b = in_channels_ * input_stride_c;
    const std::size_t output_stride_c = out_height * out_width;
    const std::size_t output_stride_b = out_channels_ * output_stride_c;

    Tensor output(output_shape);
    const float* input_data = input.data();
    float* output_data = output.data();

    // 检查是否需要填充
    const bool need_padding = (padding_ > 0);

    // 优化版本的嵌套循环
    #ifdef _OPENMP
    #pragma omp parallel for collapse(2) if(batch_size * out_channels_ > 8)
    #endif
    for (std::size_t b = 0; b < batch_size; ++b) {
        for (std::size_t oc = 0; oc < out_channels_; ++oc) {
            const Tensor& kernel = kernels_[oc];
            const float* kernel_data = kernel.data();

            for (std::size_t oh = 0; oh < out_height; ++oh) {
                for (std::size_t ow = 0; ow < out_width; ++ow) {
                    float sum = 0.0f;

                    // 预计算输出位置的偏移
                    const std::size_t output_idx = b * output_stride_b + oc * output_stride_c + oh * out_width + ow;

                    for (std::size_t ic = 0; ic < in_channels_; ++ic) {
                        const std::size_t kernel_offset = ic * kernel_shape_[0] * kernel_shape_[1];
                        const std::size_t input_offset = b * input_stride_b + ic * input_stride_c;

                        for (std::size_t kh = 0; kh < kernel_shape_[0]; ++kh) {
                            std::size_t ih = oh * stride_ + kh;
                            if (need_padding) {
                                if (ih < padding_ || ih >= height + padding_) {
                                    continue;
                                }
                                ih -= padding_;
                            }

                            if (ih < height) {
                                const std::size_t kernel_row = kernel_offset + kh * kernel_shape_[1];
                                const std::size_t input_row = input_offset + ih * width;

                                for (std::size_t kw = 0; kw < kernel_shape_[1]; ++kw) {
                                    std::size_t iw = ow * stride_ + kw;
                                    if (need_padding) {
                                        if (iw < padding_ || iw >= width + padding_) {
                                            continue;
                                        }
                                        iw -= padding_;
                                    }

                                    if (iw < width) {
                                        sum += input_data[input_row + iw] *
                                               kernel_data[kernel_row + kw];
                                    }
                                }
                            }
                        }
                    }

                    if (use_bias_) {
                        sum += bias_(oc);
                    }

                    output_data[output_idx] = sum;
                }
            }
        }
    }

    return output;
}

// ==================== 原版前向传播（保留用于测试） ====================
Tensor Conv2D::forward_naive(const Tensor& input) {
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

    // 创建输出张量
    Tensor output(output_shape);

    // 简单实现：直接卷积（未优化）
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

// ==================== 其他方法保持不变 ====================
Tensor Conv2D::col2im(const Tensor& col_matrix, const Shape& input_shape) const {
    // 保持原样...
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

    // 优化填充操作
    #ifdef _OPENMP
    #pragma omp parallel for collapse(3) if(batch_size * channels > 4)
    #endif
    for (std::size_t b = 0; b < batch_size; ++b) {
        for (std::size_t c = 0; c < channels; ++c) {
            for (std::size_t h = 0; h < height; ++h) {
                const std::size_t src_offset = ((b * channels + c) * height + h) * width;
                const std::size_t dst_offset = ((b * channels + c) * padded_height + (h + padding_)) * padded_width + padding_;

                const float* src = input.data() + src_offset;
                float* dst = padded.data() + dst_offset;
                std::memcpy(dst, src, width * sizeof(float));
            }
        }
    }

    return padded;
}

// 其他方法保持不变...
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

std::vector<Tensor> Conv2D::get_parameters() const {
    std::vector<Tensor> params;
    for (const auto& kernel : kernels_) {
        params.push_back(kernel);
    }
    if (use_bias_ && !bias_.empty()) {
        params.push_back(bias_);
    }
    return params;
}

} // namespace neural