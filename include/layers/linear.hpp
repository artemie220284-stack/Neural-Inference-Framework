#ifndef NEURAL_LINEAR_HPP
#define NEURAL_LINEAR_HPP

#include "layer.hpp"

namespace neural {

    // linear.hpp - 需要添加新的方法声明
    class Linear : public Layer {
    public:
        Linear();
        Linear(std::size_t in_features, std::size_t out_features, bool use_bias = true);

        // 前向传播
        Tensor forward(const Tensor& input) override;

        // 各种优化版本
        Tensor forward_tiled(const Tensor& input);      // 平铺算法
        Tensor forward_blas(const Tensor& input);       // BLAS版本
        Tensor forward_simple(const Tensor& input);     // 简单版本
        Tensor forward_optimized_small(const Tensor& input); // 小规模优化

        // 权重管理
        void load_weights(std::ifstream& file) override;
        void set_weights(const Tensor& weights, const Tensor& bias = Tensor());

        // 获取权重
        const Tensor& weights() const { return weights_; }
        const Tensor& bias() const { return bias_; }

        // 序列化
        void serialize(std::ofstream& file) const override;
        void deserialize(std::ifstream& file) override;

        // 信息
        LayerType type() const override { return LayerType::LINEAR; }
        std::string name() const override { return "Linear"; }
        void print_info() const override;

        // 属性
        std::size_t in_features() const { return in_features_; }
        std::size_t out_features() const { return out_features_; }
        bool has_bias() const { return use_bias_; }
        std::vector<Tensor> get_parameters() const override;
        // 需要添加的反向传播方法
        Tensor backward(const Tensor& grad_output) override;
        std::vector<Tensor> get_gradients() const override;
        void update_parameters(const std::vector<Tensor>& deltas) override;

        // 保存输入用于反向传播
        void set_last_input(const Tensor& input) { last_input_ = input; }

    private:
        void initialize_weights();

        std::size_t in_features_;
        std::size_t out_features_;
        bool use_bias_;

        Tensor weights_;  // 形状: [out_features, in_features]
        Tensor bias_;     // 形状: [out_features]
        // 添加这些成员用于反向传播
        Tensor last_input_;     // 保存前向传播的输入
        Tensor grad_weights_;   // 权重梯度
        Tensor grad_bias_;      // 偏置梯度
    };

} // namespace neural

#endif // NEURAL_LINEAR_HPP
