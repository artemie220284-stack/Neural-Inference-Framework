#include "../include/model/sequential.hpp"
#include "../include/layers/linear.hpp"
#include "../include/layers/conv2d.hpp"
#include "../include/layers/activation.hpp"
#include "../include/layers/pooling.hpp"
#include "../include/layers/flatten.hpp"
#include "../include/layers/batchnorm.hpp"
#include <fstream>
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
        throw NeuralException("Failed to open file: " + filename);
    }
    
    // 读取层数
    std::size_t num_layers;
    file.read(reinterpret_cast<char*>(&num_layers), sizeof(std::size_t));
    
    // 清除现有层
    layers_.clear();
    
    // 读取并创建每一层
    for (std::size_t i = 0; i < num_layers; ++i) {
        auto layer = create_layer_from_file(file);
        layers_.push_back(std::move(layer));
    }
    
    file.close();
}

void Sequential::save_to_file(const std::string& filename) const {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw NeuralException("Failed to open file: " + filename);
    }
    
    // 写入层数
    std::size_t num_layers = layers_.size();
    file.write(reinterpret_cast<const char*>(&num_layers), sizeof(std::size_t));
    
    // 写入每一层
    for (const auto& layer : layers_) {
        layer->serialize(file);
    }
    
    file.close();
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
    std::cout << "----------------------------------------" << std::endl;
    
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        std::cout << "Layer " << i << ": ";
        layers_[i]->print_info();
    }
    std::cout << "========================================" << std::endl;
}

Sequential Sequential::create_simple_mlp(std::size_t input_size, 
                                        std::size_t hidden_size,
                                        std::size_t output_size) {
    Sequential model("SimpleMLP");
    
    // 第一层
    model.add(std::make_unique<Linear>(input_size, hidden_size));
    model.add(std::make_unique<ReLU>());
    
    // 第二层
    model.add(std::make_unique<Linear>(hidden_size, output_size));
    model.add(std::make_unique<Softmax>());
    
    return model;
}

Sequential Sequential::create_simple_cnn() {
    Sequential model("SimpleCNN");
    
    // 第一卷积层
    model.add(std::make_unique<Conv2D>(1, 32, 3, 1, 1));
    model.add(std::make_unique<ReLU>());
    model.add(std::make_unique<MaxPool2D>(Shape{2, 2}, 2));
    
    // 第二卷积层
    model.add(std::make_unique<Conv2D>(32, 64, 3, 1, 1));
    model.add(std::make_unique<ReLU>());
    model.add(std::make_unique<MaxPool2D>(Shape{2, 2}, 2));
    
    // 展平层
    model.add(std::make_unique<Flatten>());
    
    // 全连接层
    model.add(std::make_unique<Linear>(7*7*64, 128));  // 假设输入是28x28
    model.add(std::make_unique<ReLU>());
    
    // 输出层
    model.add(std::make_unique<Linear>(128, 10));
    model.add(std::make_unique<Softmax>());
    
    return model;
}

std::unique_ptr<Layer> Sequential::create_layer_from_file(std::ifstream& file) {
    // 读取层类型
    LayerType type;
    file.read(reinterpret_cast<char*>(&type), sizeof(LayerType));
    
    std::unique_ptr<Layer> layer;
    
    switch (type) {
        case LayerType::LINEAR:
            layer = std::make_unique<Linear>();
            break;
        case LayerType::CONV2D:
            layer = std::make_unique<Conv2D>();
            break;
        case LayerType::RELU:
            layer = std::make_unique<ReLU>();
            break;
        case LayerType::SOFTMAX:
            layer = std::make_unique<Softmax>();
            break;
        case LayerType::MAXPOOL:
            layer = std::make_unique<MaxPool2D>();
            break;
        case LayerType::FLATTEN:
            layer = std::make_unique<Flatten>();
            break;
        case LayerType::BATCHNORM:
            layer = std::make_unique<BatchNorm>();
            break;
        default:
            throw NeuralException("Unknown layer type in file");
    }
    
    // 反序列化层
    layer->deserialize(file);
    
    return layer;
}
    std::vector<Tensor> Sequential::parameters() const {
    std::vector<Tensor> params;
    for (const auto& layer : layers_) {
        auto layer_params = layer->get_parameters();
        params.insert(params.end(),
                     std::make_move_iterator(layer_params.begin()),
                     std::make_move_iterator(layer_params.end()));
    }
    return params;
}

} // namespace neural
