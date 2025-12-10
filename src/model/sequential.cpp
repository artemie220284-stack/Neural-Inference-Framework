#include "../../include/model/sequential.hpp"
#include "../../include/layers/layer.hpp"
#include "../../include/layers/linear.hpp"
#include "../../include/layers/activation.hpp"
#include <fstream>
#include <memory>
#include <stdexcept>
#include <iostream>

namespace neural {

Sequential::Sequential() : name_("Sequential") {}
Sequential::Sequential(const std::string& name) : name_(name) {}

void Sequential::add(std::unique_ptr<Layer> layer) {
    layers_.push_back(std::move(layer));
}

Tensor Sequential::forward(const Tensor& input) {
    Tensor output = input;
    for (const auto& layer : layers_) {
        output = layer->forward(output);
    }
    return output;
}

void Sequential::load_from_file(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw NeuralException("Cannot open model file: " + filename);
    }
    
    // 读取层数
    std::size_t num_layers;
    file.read(reinterpret_cast<char*>(&num_layers), sizeof(num_layers));
    
    // 清空现有层
    layers_.clear();
    
    // 读取每一层
    for (std::size_t i = 0; i < num_layers; ++i) {
        // 这里需要实现 create_layer_from_file 函数
        throw NeuralException("create_layer_from_file not implemented");
    }
}

void Sequential::save_to_file(const std::string& filename) const {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw NeuralException("Cannot create model file: " + filename);
    }
    
    // 写入层数
    std::size_t num_layers = layers_.size();
    file.write(reinterpret_cast<const char*>(&num_layers), sizeof(num_layers));
    
    // 写入每一层
    for (const auto& layer : layers_) {
        layer->serialize(file);
    }
}

std::size_t Sequential::size() const { 
    return layers_.size(); 
}

const Layer* Sequential::get_layer(std::size_t index) const {
    if (index >= layers_.size()) {
        throw NeuralException("Layer index out of bounds");
    }
    return layers_[index].get();
}

Layer* Sequential::get_layer(std::size_t index) {
    if (index >= layers_.size()) {
        throw NeuralException("Layer index out of bounds");
    }
    return layers_[index].get();
}

const std::string& Sequential::name() const { 
    return name_; 
}

void Sequential::set_name(const std::string& name) { 
    name_ = name; 
}

void Sequential::print_info() const {
    std::cout << "Sequential Model: " << name_ << std::endl;
    std::cout << "Number of layers: " << layers_.size() << std::endl;
    std::cout << "Layer details:" << std::endl;
    
    int layer_idx = 0;
    for (const auto& layer : layers_) {
        std::cout << "  Layer " << layer_idx++ << ": ";
        layer->print_info();
    }
}

Sequential Sequential::create_simple_mlp(std::size_t input_size, 
                                        std::size_t hidden_size,
                                        std::size_t output_size) {
    Sequential model("SimpleMLP");

    // 第一层
    auto layer1 = std::make_unique<Linear>(input_size, hidden_size);
    layer1->set_weights(
        Tensor(Shape{hidden_size, input_size}).random_uniform(-0.1f, 0.1f),
        Tensor(Shape{hidden_size}).random_uniform(-0.1f, 0.1f)
    );

    // 第二层
    auto layer2 = std::make_unique<Linear>(hidden_size, output_size);
    layer2->set_weights(
        Tensor(Shape{output_size, hidden_size}).random_uniform(-0.1f, 0.1f),
        Tensor(Shape{output_size}).random_uniform(-0.1f, 0.1f)
    );

    model.add(std::move(layer1));
    model.add(std::make_unique<ReLU>());
    model.add(std::move(layer2));
    model.add(std::make_unique<Softmax>());

    return model;
}

Sequential Sequential::create_simple_cnn() {
    Sequential model("SimpleCNN");
    
    // 模拟卷积层
    auto conv1 = std::make_unique<Linear>(28*28, 128);
    conv1->set_weights(
        Tensor({128, 28*28}).random_uniform(-0.1f, 0.1f),
        Tensor({128}).random_uniform(-0.1f, 0.1f)
    );
    
    // 模拟第二个全连接层
    auto fc1 = std::make_unique<Linear>(128, 64);
    fc1->set_weights(
        Tensor({64, 128}).random_uniform(-0.1f, 0.1f),
        Tensor({64}).random_uniform(-0.1f, 0.1f)
    );
    
    // 输出层
    auto fc2 = std::make_unique<Linear>(64, 10);
    fc2->set_weights(
        Tensor({10, 64}).random_uniform(-0.1f, 0.1f),
        Tensor({10}).random_uniform(-0.1f, 0.1f)
    );
    
    model.add(std::move(conv1));
    model.add(std::make_unique<ReLU>());
    model.add(std::move(fc1));
    model.add(std::make_unique<ReLU>());
    model.add(std::move(fc2));
    model.add(std::make_unique<Softmax>());
    
    return model;
}

} // namespace neural
