#ifndef NEURAL_POOLING_HPP
#define NEURAL_POOLING_HPP

#include "layer.hpp"

namespace neural {

class Pooling : public Layer {
public:
    enum class PoolType {
        MAX,
        AVG
    };
    
    Pooling();
    Pooling(PoolType pool_type, const Shape& pool_size, 
            std::size_t stride = 1, std::size_t padding = 0);
    
    // 前向传播
    Tensor forward(const Tensor& input) override;
    
    // 权重管理（池化层没有权重）
    void load_weights(std::ifstream& file) override { /* 无操作 */ }
    
    // 序列化
    void serialize(std::ofstream& file) const override;
    void deserialize(std::ifstream& file) override;
    
    // 信息
    LayerType type() const override { return LayerType::MAXPOOL; }
    std::string name() const override;
    void print_info() const override;
    
    // 属性
    PoolType pool_type() const { return pool_type_; }
    Shape pool_size() const { return pool_size_; }
    std::size_t stride() const { return stride_; }
    std::size_t padding() const { return padding_; }
    Shape compute_output_shape(const Shape& input_shape) const;
    Tensor backward(const Tensor& grad_output) override;
    std::vector<Tensor> get_gradients() const override;
    void update_parameters(const std::vector<Tensor>& deltas) override;
private:

    Tensor pad_input(const Tensor& input) const;
    
private:
    PoolType pool_type_;
    Shape pool_size_;  // [pool_h, pool_w]
    std::size_t stride_;
    std::size_t padding_;
    
    // 缓存用于反向传播（虽然推理不需要，但保留结构）
    mutable Tensor last_input_;
    mutable std::vector<std::size_t> max_indices_;

    void max_pool_forward(const Tensor& input, Tensor& output,
                     std::size_t batch_size, std::size_t channels,
                     std::size_t in_height, std::size_t in_width,
                     std::size_t out_height, std::size_t out_width);

    void avg_pool_forward(const Tensor& input, Tensor& output,
                         std::size_t batch_size, std::size_t channels,
                         std::size_t in_height, std::size_t in_width,
                         std::size_t out_height, std::size_t out_width);
};

// 具体池化层的便捷类
class MaxPool2D : public Pooling {
public:
    MaxPool2D(const Shape& pool_size = {2, 2}, 
              std::size_t stride = 2, std::size_t padding = 0)
        : Pooling(Pooling::PoolType::MAX, pool_size, stride, padding) {}
};

class AvgPool2D : public Pooling {
public:
    AvgPool2D(const Shape& pool_size = {2, 2},
              std::size_t stride = 2, std::size_t padding = 0)
        : Pooling(Pooling::PoolType::AVG, pool_size, stride, padding) {}
};

} // namespace neural

#endif // NEURAL_POOLING_HPP
