#ifndef NEURAL_SEQUENTIAL_HPP
#define NEURAL_SEQUENTIAL_HPP

#include "layers/layer.hpp"
#include "core/tensor.hpp"
#include <memory>
#include <string>
#include <vector>
#include <functional>

namespace neural {

class Sequential {
private:
    std::vector<std::unique_ptr<Layer>> layers_;
    std::string name_;
    
public:
    Sequential();
    explicit Sequential(const std::string& name);
    std::vector<Tensor> parameters() const;
    // 添加层
    void add(std::unique_ptr<Layer> layer);
    
    // 前向传播
    Tensor forward(const Tensor& input);
    
    // 加载模型权重文件
    void load_from_file(const std::string& filename);
    
    // 保存模型权重文件
    void save_to_file(const std::string& filename) const;
    
    // 获取层数
    std::size_t size() const;
    
    // 获取指定层的指针（只读）
    const Layer* get_layer(std::size_t index) const;
    
    // 获取指定层的指针（可修改）
    Layer* get_layer(std::size_t index);
    
    // 获取模型名称
    const std::string& name() const;
    
    // 设置模型名称
    void set_name(const std::string& name);
    
    // 打印模型信息
    void print_info() const;
    
    // 创建一个简单的MLP模型示例
    static Sequential create_simple_mlp(std::size_t input_size, 
                                        std::size_t hidden_size,
                                        std::size_t output_size);

    // 创建一个简单的CNN模型示例
    static Sequential create_simple_cnn();
    Tensor backward(const Tensor& grad_output);
    std::vector<Tensor> get_parameters() const;
    std::vector<Tensor> get_gradients() const;
    void update_parameters(const std::vector<Tensor>& deltas);
private:
    // 从文件创建层（内部使用）
    std::unique_ptr<Layer> create_layer_from_file(std::ifstream& file);
};

} // namespace neural

#endif // NEURAL_SEQUENTIAL_HPP
