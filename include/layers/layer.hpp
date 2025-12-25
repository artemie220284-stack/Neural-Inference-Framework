#ifndef NEURAL_LAYER_HPP
#define NEURAL_LAYER_HPP

#include "../core/tensor.hpp"
#include <memory>
#include <string>

namespace neural {

class Layer {
public:
    virtual ~Layer() = default;
    
    // 前向传播
    virtual Tensor forward(const Tensor& input) = 0;
    
    // 加载权重
    virtual void load_weights(std::ifstream& file) = 0;

    virtual std::vector<Tensor> get_parameters() const { return {}; }
    // 获取层类型
    virtual LayerType type() const = 0;
    
    // 获取层名称
    virtual std::string name() const = 0;
    
    // 序列化/反序列化
    virtual void serialize(std::ofstream& file) const = 0;
    virtual void deserialize(std::ifstream& file) = 0;
    
    // 打印层信息
    virtual void print_info() const = 0;
    virtual Tensor backward(const Tensor& grad_output) = 0;
    virtual std::vector<Tensor> get_gradients() const = 0;
    virtual void update_parameters(const std::vector<Tensor>& deltas) = 0;
};

// 层工厂函数（用于创建层）
std::unique_ptr<Layer> create_layer(LayerType type);
std::unique_ptr<Layer> create_layer_from_file(std::ifstream& file);

} // namespace neural

#endif // NEURAL_LAYER_HPP
