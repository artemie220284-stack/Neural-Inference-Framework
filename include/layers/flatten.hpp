#ifndef NEURAL_FLATTEN_HPP
#define NEURAL_FLATTEN_HPP

#include "layer.hpp"

namespace neural {

    class Flatten : public Layer {
    public:
        Flatten();

        // 前向传播
        Tensor forward(const Tensor& input) override;

        // 权重管理（展平层没有权重）
        void load_weights(std::ifstream& file) override { /* 无操作 */ }

        // 序列化
        void serialize(std::ofstream& file) const override;
        void deserialize(std::ifstream& file) override;

        // 信息
        LayerType type() const override { return LayerType::FLATTEN; }
        std::string name() const override { return "Flatten"; }
        void print_info() const override;

        Tensor backward(const Tensor& grad_output) override;
        std::vector<Tensor> get_gradients() const override;
        void update_parameters(const std::vector<Tensor>& deltas) override;

    private:
        Shape input_shape_;  // 缓存输入形状用于打印信息
    };

} // namespace neural

#endif // NEURAL_FLATTEN_HPP