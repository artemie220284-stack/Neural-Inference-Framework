#ifndef NEURAL_ACTIVATION_HPP
#define NEURAL_ACTIVATION_HPP

#include "layer.hpp"

namespace neural {

class Activation : public Layer {
public:
    explicit Activation(LayerType activation_type);
    
    // 前向传播
    Tensor forward(const Tensor& input) override;
    
    // 权重管理（激活函数没有权重）
    void load_weights(std::ifstream& file) override { /* 无操作 */ }
    
    // 序列化
    void serialize(std::ofstream& file) const override;
    void deserialize(std::ifstream& file) override;
    
    // 信息
    LayerType type() const override { return activation_type_; }
    std::string name() const override;
    void print_info() const override;
    
    // 激活函数静态方法
    static Tensor relu(const Tensor& input);
    static Tensor softmax(const Tensor& input, int axis = -1);
    static Tensor sigmoid(const Tensor& input);
    static Tensor tanh(const Tensor& input);
    Tensor backward(const Tensor& grad_output) override;
    std::vector<Tensor> get_gradients() const override;
    void update_parameters(const std::vector<Tensor>& deltas) override;
private:
    LayerType activation_type_;
    Tensor last_input_;
};

// 具体激活函数的便捷类
class ReLU : public Activation {
public:
    ReLU() : Activation(LayerType::RELU) {}
};

class Softmax : public Activation {
public:
    Softmax() : Activation(LayerType::SOFTMAX) {}
};

class Sigmoid : public Activation {
public:
    Sigmoid() : Activation(LayerType::SIGMOID) {}  // 注意：这里复用SOFTMAX类型，实际需要扩展
};

} // namespace neural

#endif // NEURAL_ACTIVATION_HPP
