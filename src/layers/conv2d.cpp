// conv2d.cpp - 优化版本
#include "../../include/layers/conv2d.hpp"
#include <iostream>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <chrono>
#include <omp.h>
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

    // col矩阵尺寸
    const std::size_t col_height = kernel_size * channels;
    const std::size_t col_width = out_spatial * batch_size;

    Tensor col_matrix(Shape{col_height, col_width});
    float* col_data = col_matrix.data();

    // ============ 核心优化：避免填充，直接计算 ============
    const std::size_t padded_h = height + 2 * padding_;
    const std::size_t padded_w = width + 2 * padding_;

    // 预计算所有输入位置的有效范围
    struct InputRange {
        std::size_t h_start, h_end;
        std::size_t w_start, w_end;
    };

    // 为每个输出位置预计算输入范围
    std::vector<InputRange> output_ranges(out_spatial);
    for (std::size_t oh = 0; oh < out_height; ++oh) {
        for (std::size_t ow = 0; ow < out_width; ++ow) {
            InputRange& range = output_ranges[oh * out_width + ow];
            range.h_start = oh * stride_;
            range.h_end = range.h_start + kernel_h;
            range.w_start = ow * stride_;
            range.w_end = range.w_start + kernel_w;
        }
    }

    // ============ 优化的主循环 ============
    // 策略：以输入通道和卷积核位置为外层，连续访问内存
    #ifdef _OPENMP
    #pragma omp parallel for collapse(2) if(channels * kernel_size > 16)
    #endif
    for (std::size_t c = 0; c < channels; ++c) {
        for (std::size_t k = 0; k < kernel_size; ++k) {
            const std::size_t kh = k / kernel_w;
            const std::size_t kw = k % kernel_w;

            // col矩阵的行偏移
            const std::size_t col_row = (c * kernel_size + k) * col_width;
            float* col_row_ptr = col_data + col_row;

            // 遍历所有batch和输出位置
            for (std::size_t b = 0; b < batch_size; ++b) {
                // 输入基址
                const float* input_base = input.data() +
                                         (b * channels + c) * height * width;

                for (std::size_t oh = 0; oh < out_height; ++oh) {
                    const InputRange& range = output_ranges[oh * out_width];
                    const std::size_t ih = range.h_start + kh - padding_;

                    // 检查是否在有效范围内
                    if (ih < 0 || ih >= height) {
                        // 填充区域，设置为0
                        const std::size_t col_start = b * out_spatial + oh * out_width;
                        std::memset(col_row_ptr + col_start, 0, out_width * sizeof(float));
                        continue;
                    }

                    for (std::size_t ow = 0; ow < out_width; ++ow) {
                        const std::size_t iw = range.w_start + kw - padding_;

                        if (iw < 0 || iw >= width) {
                            // 填充区域
                            col_row_ptr[b * out_spatial + oh * out_width + ow] = 0.0f;
                        } else {
                            // 有效数据
                            col_row_ptr[b * out_spatial + oh * out_width + ow] =
                                input_base[ih * width + iw];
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
    NEURAL_ASSERT(input.ndim() == 4, "Conv2D input must be 4D");
    NEURAL_ASSERT(input.shape()[1] == in_channels_, "Input channel mismatch");

    // 智能算法选择（根据卷积参数）
    if (should_use_im2col()) {
        return forward_optimized(input);  // 使用im2col+GEMM
    } else {
        return forward_optimized_no_blas(input);  // 使用优化循环
    }
}

    // 新增：智能算法选择函数
    bool Conv2D::should_use_im2col() const {
    // 经验法则：大核、多通道、大批量时使用im2col
    size_t kernel_area = kernel_shape_[0] * kernel_shape_[1];
    size_t channel_product = in_channels_ * out_channels_;

    // 阈值可根据测试调整
    return (kernel_area > 9) &&           // 3x3以上
           (channel_product > 64) &&      // 通道数较多
           (kernel_area * channel_product > 512);  // 总体计算量大
}
// ==================== 优化的前向传播（使用OpenBLAS） ====================
Tensor Conv2D::forward_optimized(const Tensor& input) {
    last_input_ = input;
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
    last_input_ = input;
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

    // 提前计算参数减少重复计算
    const std::size_t kernel_size = kernel_shape_[0] * kernel_shape_[1];
    const std::size_t input_spatial = in_height * in_width;
    const std::size_t output_spatial = out_height * out_width;


    const float* input_data = input.data();
    float* output_data = output.data();

    // 一次性计算所有偏置（如果有）
    std::vector<float> bias_add(out_channels_, 0.0f);
    if (use_bias_) {
        for (std::size_t oc = 0; oc < out_channels_; ++oc) {
            bias_add[oc] = bias_(oc);
        }
    }

    // 优化：减少循环层数，合并维度
    // 批量 × 输出通道 × 空间位置作为外层循环
    #pragma omp parallel for collapse(2) if(batch_size * out_channels_ > 4)
    for (std::size_t b = 0; b < batch_size; ++b) {
        for (std::size_t oc = 0; oc < out_channels_; ++oc) {
            const Tensor& kernel = kernels_[oc];
            const float* kernel_data = kernel.data();

            // 预计算输出基址
            float* output_base = &output_data[b * out_channels_ * output_spatial + oc * output_spatial];

            for (std::size_t oh = 0; oh < out_height; ++oh) {
                for (std::size_t ow = 0; ow < out_width; ++ow) {
                    std::size_t output_idx = oh * out_width + ow;
                    float sum = bias_add[oc];  // 直接使用偏置

                    // 优化：预计算卷积窗口的起始位置
                    std::size_t oh_stride = oh * stride_;
                    std::size_t ow_stride = ow * stride_;

                    // 内层循环优化：合并通道和空间维度
                    for (std::size_t ic = 0; ic < in_channels_; ++ic) {
                        const std::size_t kernel_base = ic * kernel_size;
                        const std::size_t input_base = (b * in_channels_ + ic) * input_spatial;

                        // 使用局部变量累积，减少内存访问
                        float channel_sum = 0.0f;
                        for (std::size_t kh = 0; kh < kernel_shape_[0]; ++kh) {
                            std::size_t ih = oh_stride + kh;
                            if (padding_ > 0) {
                                if (ih < padding_ || ih >= in_height + padding_) continue;
                                ih -= padding_;
                            }
                            if (ih >= in_height) continue;

                            const std::size_t kernel_row = kernel_base + kh * kernel_shape_[1];
                            const std::size_t input_row = input_base + ih * in_width;

                            for (std::size_t kw = 0; kw < kernel_shape_[1]; ++kw) {
                                std::size_t iw = ow_stride + kw;
                                if (padding_ > 0) {
                                    if (iw < padding_ || iw >= in_width + padding_) continue;
                                    iw -= padding_;
                                }
                                if (iw >= in_width) continue;

                                // 一次乘加
                                channel_sum += input_data[input_row + iw] *
                                              kernel_data[kernel_row + kw];
                            }
                        }
                        sum += channel_sum;
                    }

                    output_base[output_idx] = sum;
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
// 在 conv2d.cpp 末尾添加（在最后一个花括号前）：

Tensor Conv2D::backward(const Tensor& grad_output) {
    NEURAL_ASSERT(!last_input_.empty(), "No forward pass performed");
    NEURAL_ASSERT(grad_output.ndim() == 4, "Gradient must be 4D");

    const std::size_t batch_size = grad_output.shape()[0];
    const std::size_t out_channels = grad_output.shape()[1];
    const std::size_t out_height = grad_output.shape()[2];
    const std::size_t out_width = grad_output.shape()[3];

    NEURAL_ASSERT(out_channels == out_channels_, "Output channel mismatch");

    const std::size_t in_channels = in_channels_;
    const std::size_t kernel_h = kernel_shape_[0];
    const std::size_t kernel_w = kernel_shape_[1];
    const std::size_t in_height = last_input_.shape()[2];
    const std::size_t in_width = last_input_.shape()[3];

    // ============ 1. 预计算所有映射关系 ============
    // 为每个输入位置预计算所有相关卷积核偏移
    std::vector<std::vector<LocalKernelOffset>> input_mappings(in_height * in_width);

    // 一次性预计算所有有效映射
    for (std::size_t oh = 0; oh < out_height; ++oh) {
        for (std::size_t ow = 0; ow < out_width; ++ow) {
            const std::size_t output_idx = oh * out_width + ow;
            const std::size_t base_ih = oh * stride_;
            const std::size_t base_iw = ow * stride_;

            // 检查这个输出位置影响哪些输入位置
            for (std::size_t kh = 0; kh < kernel_h; ++kh) {
                const std::size_t ih = base_ih + kh;
                if (ih >= in_height) continue;

                for (std::size_t kw = 0; kw < kernel_w; ++kw) {
                    const std::size_t iw = base_iw + kw;
                    if (iw >= in_width) continue;

                    const std::size_t input_idx = ih * in_width + iw;
                    input_mappings[input_idx].push_back({kh, kw, output_idx});
                }
            }
        }
    }

    // ============ 2. 初始化梯度 ============
    Tensor grad_input(last_input_.shape());
    grad_input.fill(0.0f);

    // 预分配权重梯度张量
    grad_kernels_.resize(out_channels_);
    std::vector<float*> grad_kernel_ptrs(out_channels_);

    const std::size_t kernel_total_size = in_channels * kernel_h * kernel_w;

    for (std::size_t oc = 0; oc < out_channels_; ++oc) {
        grad_kernels_[oc] = Tensor(Shape{in_channels, kernel_h, kernel_w});
        grad_kernels_[oc].fill(0.0f);
        grad_kernel_ptrs[oc] = grad_kernels_[oc].data();
    }

    // 偏置梯度
    Tensor grad_bias_local;
    float* grad_bias_ptr = nullptr;
    if (use_bias_) {
        grad_bias_ = Tensor(Shape{out_channels_});
        grad_bias_.fill(0.0f);
        grad_bias_ptr = grad_bias_.data();
    }

    // ============ 3. 获取数据指针 ============
    const std::size_t in_spatial = in_height * in_width;
    const std::size_t out_spatial = out_height * out_width;

    const float* grad_output_data = grad_output.data();
    const float* last_input_data = last_input_.data();
    float* grad_input_data = grad_input.data();

    // ============ 4. 优化的并行计算 ============
#ifdef _OPENMP
    // 决定是否使用并行
    const std::size_t total_operations = batch_size * in_channels * in_spatial * out_channels_;
    const bool use_parallel = (total_operations > 50000);

    if (use_parallel) {
        // 获取线程数
        const int num_threads = omp_get_max_threads();

        // 线程本地存储结构
        struct ThreadLocalData {
            std::vector<float> grad_input_buf;
            std::vector<std::vector<float>> grad_kernels_buf;
            std::vector<float> grad_bias_buf;

            ThreadLocalData(std::size_t grad_input_size, std::size_t out_channels,
                          std::size_t kernel_size, bool use_bias)
                : grad_input_buf(grad_input_size, 0.0f),
                  grad_kernels_buf(out_channels),
                  grad_bias_buf(use_bias ? out_channels : 0, 0.0f) {
                for (auto& buf : grad_kernels_buf) {
                    buf.assign(kernel_size, 0.0f);
                }
            }
        };

        // 预分配线程本地存储
        std::vector<std::unique_ptr<ThreadLocalData>> thread_data(num_threads);

        #pragma omp parallel
        {
            const int tid = omp_get_thread_num();

            #pragma omp single nowait
            {
                for (int i = 0; i < num_threads; ++i) {
                    thread_data[i] = std::make_unique<ThreadLocalData>(
                        grad_input.size(), out_channels_, kernel_total_size, use_bias_);
                }
            }

            #pragma omp barrier

            ThreadLocalData& local = *thread_data[tid];

            // 并行处理batch
            #pragma omp for schedule(dynamic, 1)
            for (std::size_t b = 0; b < batch_size; ++b) {
                // 处理每个输入位置
                for (std::size_t input_idx = 0; input_idx < in_spatial; ++input_idx) {
                    const auto& mappings = input_mappings[input_idx];
                    if (mappings.empty()) continue;

                    // 处理每个输入通道
                    for (std::size_t ic = 0; ic < in_channels; ++ic) {
                        const float input_val = last_input_data[
                            (b * in_channels + ic) * in_spatial + input_idx];

                        float grad_input_acc = 0.0f;

                        // 处理所有相关的映射
                        for (const auto& mapping : mappings) {
                            const std::size_t oh = mapping.output_idx / out_width;
                            const std::size_t ow = mapping.output_idx % out_width;

                            // 获取梯度输出位置
                            const std::size_t grad_output_pos =
                                (b * out_channels_ * out_spatial) +
                                (oh * out_width + ow);

                            // 处理所有输出通道
                            for (std::size_t oc = 0; oc < out_channels_; ++oc) {
                                const float grad_val = grad_output_data[
                                    grad_output_pos + oc * out_spatial];

                                if (std::abs(grad_val) > 1e-8f) {
                                    // 获取卷积核值
                                    const float kernel_val = kernels_[oc](
                                        ic, mapping.kh, mapping.kw);

                                    // 累积输入梯度
                                    grad_input_acc += grad_val * kernel_val;

                                    // 累积权重梯度
                                    const std::size_t kernel_idx =
                                        ic * kernel_h * kernel_w +
                                        mapping.kh * kernel_w + mapping.kw;

                                    local.grad_kernels_buf[oc][kernel_idx] +=
                                        grad_val * input_val;

                                    // 累积偏置梯度
                                    if (use_bias_) {
                                        local.grad_bias_buf[oc] += grad_val;
                                    }
                                }
                            }
                        }

                        // 存储到线程本地缓冲区
                        if (std::abs(grad_input_acc) > 1e-8f) {
                            local.grad_input_buf[
                                (b * in_channels + ic) * in_spatial + input_idx] =
                                grad_input_acc;
                        }
                    }
                }
            }

            // 合并线程本地结果到全局
            #pragma omp critical
            {
                // 合并输入梯度
                for (std::size_t i = 0; i < grad_input.size(); ++i) {
                    grad_input_data[i] += local.grad_input_buf[i];
                }

                // 合并权重梯度
                for (std::size_t oc = 0; oc < out_channels_; ++oc) {
                    float* global_grad = grad_kernel_ptrs[oc];
                    const std::vector<float>& local_grad = local.grad_kernels_buf[oc];

                    for (std::size_t i = 0; i < kernel_total_size; ++i) {
                        global_grad[i] += local_grad[i];
                    }
                }

                // 合并偏置梯度
                if (use_bias_) {
                    for (std::size_t oc = 0; oc < out_channels_; ++oc) {
                        grad_bias_ptr[oc] += local.grad_bias_buf[oc];
                    }
                }
            }
        }
    } else {
        // 串行版本
        compute_backward_serial(grad_output_data, last_input_data, grad_input_data,
                               grad_kernel_ptrs, grad_bias_ptr,
                               input_mappings, batch_size, in_channels,
                               in_height, in_width, out_height, out_width);
    }
#else
    // 无OpenMP的串行版本
    compute_backward_serial(grad_output_data, last_input_data, grad_input_data,
                           grad_kernel_ptrs, grad_bias_ptr,
                           input_mappings, batch_size, in_channels,
                           in_height, in_width, out_height, out_width);
#endif

    // ============ 5. 平均梯度 ============
    const float inv_batch = 1.0f / static_cast<float>(batch_size);

    // 平均权重梯度
    for (std::size_t oc = 0; oc < out_channels_; ++oc) {
        float* grad_kernel = grad_kernel_ptrs[oc];
        const std::size_t size = kernel_total_size;

        // 向量化友好的循环
        for (std::size_t i = 0; i < size; ++i) {
            grad_kernel[i] *= inv_batch;
        }
    }

    // 平均偏置梯度
    if (use_bias_) {
        for (std::size_t i = 0; i < out_channels_; ++i) {
            grad_bias_ptr[i] *= inv_batch;
        }
    }

    return grad_input;
}

// ============ 辅助函数实现 ============
void Conv2D::compute_backward_serial(
    const float* grad_output_data,
    const float* last_input_data,
    float* grad_input_data,
    const std::vector<float*>& grad_kernel_ptrs,
    float* grad_bias_ptr,
    const std::vector<std::vector<LocalKernelOffset>>& input_mappings,
    std::size_t batch_size,
    std::size_t in_channels,
    std::size_t in_height,
    std::size_t in_width,
    std::size_t out_height,
    std::size_t out_width) {

    const std::size_t in_spatial = in_height * in_width;
    const std::size_t out_spatial = out_height * out_width;
    const std::size_t kernel_h = kernel_shape_[0];
    const std::size_t kernel_w = kernel_shape_[1];
    const std::size_t out_channels = grad_kernel_ptrs.size();

    for (std::size_t b = 0; b < batch_size; ++b) {
        // 批量处理输入位置
        for (std::size_t input_idx = 0; input_idx < in_spatial; ++input_idx) {
            const auto& mappings = input_mappings[input_idx];
            if (mappings.empty()) continue;

            // 处理每个输入通道
            for (std::size_t ic = 0; ic < in_channels; ++ic) {
                const float input_val = last_input_data[
                    (b * in_channels + ic) * in_spatial + input_idx];

                float grad_input_acc = 0.0f;

                // 处理所有相关的映射
                for (const auto& mapping : mappings) {
                    const std::size_t oh = mapping.output_idx / out_width;
                    const std::size_t ow = mapping.output_idx % out_width;

                    // 梯度输出位置
                    const std::size_t grad_output_pos =
                        (b * out_channels * out_spatial) +
                        (oh * out_width + ow);

                    // 处理输出通道
                    for (std::size_t oc = 0; oc < out_channels; ++oc) {
                        const float grad_val = grad_output_data[
                            grad_output_pos + oc * out_spatial];

                        if (std::abs(grad_val) > 1e-8f) {
                            // 获取卷积核值
                            const float kernel_val = kernels_[oc](
                                ic, mapping.kh, mapping.kw);

                            grad_input_acc += grad_val * kernel_val;

                            // 更新权重梯度
                            const std::size_t kernel_idx =
                                ic * kernel_h * kernel_w +
                                mapping.kh * kernel_w + mapping.kw;

                            grad_kernel_ptrs[oc][kernel_idx] +=
                                grad_val * input_val;

                            // 更新偏置梯度
                            if (use_bias_ && grad_bias_ptr) {
                                grad_bias_ptr[oc] += grad_val;
                            }
                        }
                    }
                }

                // 存储输入梯度
                if (std::abs(grad_input_acc) > 1e-8f) {
                    grad_input_data[
                        (b * in_channels + ic) * in_spatial + input_idx] =
                        grad_input_acc;
                }
            }
        }
    }
}

std::vector<Tensor> Conv2D::get_gradients() const {
    std::vector<Tensor> grads;

    // 添加权重梯度
    for (const auto& grad_kernel : grad_kernels_) {
        if (!grad_kernel.empty()) {
            grads.push_back(grad_kernel);
        }
    }

    // 添加偏置梯度
    if (use_bias_ && !grad_bias_.empty()) {
        grads.push_back(grad_bias_);
    }

    return grads;
}

void Conv2D::update_parameters(const std::vector<Tensor>& deltas) {
    // 更新权重
    std::size_t param_idx = 0;

    // 更新卷积核
    for (std::size_t oc = 0; oc < out_channels_; ++oc) {
        if (param_idx < deltas.size()) {
            const Tensor& delta = deltas[param_idx];
            for (std::size_t i = 0; i < kernels_[oc].size(); ++i) {
                kernels_[oc].data()[i] += delta.data()[i];
            }
            param_idx++;
        }
    }

    // 更新偏置
    if (use_bias_ && param_idx < deltas.size()) {
        const Tensor& delta = deltas[param_idx];
        for (std::size_t i = 0; i < bias_.size(); ++i) {
            bias_.data()[i] += delta.data()[i];
        }
    }
}
} // namespace neural