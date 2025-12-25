#ifndef NEURAL_CONV2D_HPP
#define NEURAL_CONV2D_HPP

#include "layer.hpp"
#include <vector>

namespace neural {

// 前置声明结构体
struct LocalKernelOffset {
    std::size_t kh, kw;
    std::size_t output_idx;
};

class Conv2D : public Layer {
public:
    Conv2D();
    Conv2D(std::size_t in_channels, std::size_t out_channels,
           std::size_t kernel_size, std::size_t stride = 1,
           std::size_t padding = 0, bool use_bias = true);
    Conv2D(std::size_t in_channels, std::size_t out_channels,
           const Shape& kernel_shape, std::size_t stride = 1,
           std::size_t padding = 0, bool use_bias = true);

    // 前向传播
    Tensor forward(const Tensor& input) override;

    // 优化的前向传播版本
    Tensor forward_optimized(const Tensor& input);
    Tensor forward_optimized_no_blas(const Tensor& input);
    Tensor forward_naive(const Tensor& input);  // 保留用于测试

    // 权重管理
    void load_weights(std::ifstream& file) override;
    void set_weights(const std::vector<Tensor>& kernels, const Tensor& bias = Tensor());

    // 序列化
    void serialize(std::ofstream& file) const override;
    void deserialize(std::ifstream& file) override;

    // 信息
    LayerType type() const override { return LayerType::CONV2D; }
    std::string name() const override { return "Conv2D"; }
    void print_info() const override;

    // 属性
    std::size_t in_channels() const { return in_channels_; }
    std::size_t out_channels() const { return out_channels_; }
    Shape kernel_shape() const { return kernel_shape_; }
    std::size_t stride() const { return stride_; }
    std::size_t padding() const { return padding_; }
    bool has_bias() const { return use_bias_; }

    // im2col算法接口
    Tensor im2col(const Tensor& input) const;
    Tensor col2im(const Tensor& col_matrix, const Shape& input_shape) const;
    Shape compute_output_shape(const Shape& input_shape) const;
    Tensor pad_input(const Tensor& input) const;
    std::vector<Tensor> get_parameters() const override;

    // 反向传播
    Tensor backward(const Tensor& grad_output) override;
    std::vector<Tensor> get_gradients() const override;
    void update_parameters(const std::vector<Tensor>& deltas) override;

private:
    void initialize_weights();
    bool should_use_im2col() const;

    // 辅助函数
    void compute_backward_serial(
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
        std::size_t out_width);

    // 成员变量
    std::size_t in_channels_;
    std::size_t out_channels_;
    Shape kernel_shape_;  // [kernel_h, kernel_w]
    std::size_t stride_;
    std::size_t padding_;
    bool use_bias_;

    std::vector<Tensor> kernels_;  // 每个输出通道一个kernel [out_channels][in_channels][kernel_h][kernel_w]
    Tensor bias_;  // 形状: [out_channels]

    // 缓存用于反向传播
    mutable Tensor last_input_;
    mutable Tensor last_col_;

    // 梯度成员
    mutable std::vector<Tensor> grad_kernels_;
    mutable Tensor grad_bias_;
};

} // namespace neural

#endif // NEURAL_CONV2D_HPP