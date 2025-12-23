#include "../include/model/cnn.hpp"
#include <iostream>
#include <fstream>
#include <sstream>

namespace neural {

CNN::CNN() {
    initialize_with_default_config();
}

CNN::CNN(const Config& config) : config_(config) {
    build_network();
}

CNN::CNN(int input_channels, int num_classes) {
    config_.input_channels = input_channels;
    config_.num_classes = num_classes;
    build_network();
}

void CNN::initialize_with_default_config() {
    config_.input_channels = 1;
    config_.num_classes = 10;
    config_.conv_channels = {32, 64, 128};
    config_.conv_kernels = {3, 3, 3};
    config_.fc_neurons = 256;
    config_.dropout_rate = 0.5f;
    config_.activation = "relu";
    
    build_network();
}

void CNN::build_network() {
    sequential_ = std::make_unique<Sequential>("MNIST_CNN");
    
    // 第一卷积块
    sequential_->add(std::make_unique<Conv2D>(
        config_.input_channels,  // 输入通道数
        32,                      // 输出通道数
        3,                       // 卷积核大小
        1,                       // stride
        1                        // padding
    ));
    
    // BatchNorm和激活函数
    sequential_->add(std::make_unique<BatchNorm>(32));
    sequential_->add(std::make_unique<ReLU>());
    
    // 第一池化层
    sequential_->add(std::make_unique<MaxPool2D>(Shape{2, 2}, 2));
    
    // 第二卷积块
    sequential_->add(std::make_unique<Conv2D>(32, 64, 3, 1, 1));
    sequential_->add(std::make_unique<BatchNorm>(64));
    sequential_->add(std::make_unique<ReLU>());
    sequential_->add(std::make_unique<MaxPool2D>(Shape{2, 2}, 2));
    
    // 第三卷积块
    sequential_->add(std::make_unique<Conv2D>(64, 128, 3, 1, 1));
    sequential_->add(std::make_unique<BatchNorm>(128));
    sequential_->add(std::make_unique<ReLU>());
    sequential_->add(std::make_unique<MaxPool2D>(Shape{2, 2}, 2));
    
    // 展平层
    sequential_->add(std::make_unique<Flatten>());
    
    // 全连接层
    sequential_->add(std::make_unique<Linear>(3*3*128, config_.fc_neurons));
    sequential_->add(std::make_unique<ReLU>());
    
    // 输出层
    sequential_->add(std::make_unique<Linear>(config_.fc_neurons, config_.num_classes));
    sequential_->add(std::make_unique<Softmax>());
}

Tensor CNN::forward(const Tensor& input) {
    return sequential_->forward(input);
}

std::vector<Tensor> CNN::parameters() const {
    return sequential_->parameters();
}

void CNN::save(const std::string& filename) const {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw NeuralException("Failed to open file for saving: " + filename);
    }
    
    // 保存配置
    file.write(reinterpret_cast<const char*>(&config_.input_channels), sizeof(int));
    file.write(reinterpret_cast<const char*>(&config_.num_classes), sizeof(int));
    
    // 保存conv_channels
    int num_conv_channels = config_.conv_channels.size();
    file.write(reinterpret_cast<const char*>(&num_conv_channels), sizeof(int));
    for (int channels : config_.conv_channels) {
        file.write(reinterpret_cast<const char*>(&channels), sizeof(int));
    }
    
    // 保存conv_kernels
    int num_conv_kernels = config_.conv_kernels.size();
    file.write(reinterpret_cast<const char*>(&num_conv_kernels), sizeof(int));
    for (int kernel : config_.conv_kernels) {
        file.write(reinterpret_cast<const char*>(&kernel), sizeof(int));
    }
    
    file.write(reinterpret_cast<const char*>(&config_.fc_neurons), sizeof(int));
    file.write(reinterpret_cast<const char*>(&config_.dropout_rate), sizeof(float));
    
    // 保存activation字符串长度和内容
    int activation_len = config_.activation.size();
    file.write(reinterpret_cast<const char*>(&activation_len), sizeof(int));
    file.write(config_.activation.c_str(), activation_len);
    
    // 保存模型权重
    sequential_->save_to_file(filename + ".weights");
    
    file.close();
}

void CNN::load(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw NeuralException("Failed to open file for loading: " + filename);
    }
    
    // 加载配置
    file.read(reinterpret_cast<char*>(&config_.input_channels), sizeof(int));
    file.read(reinterpret_cast<char*>(&config_.num_classes), sizeof(int));
    
    // 加载conv_channels
    int num_conv_channels;
    file.read(reinterpret_cast<char*>(&num_conv_channels), sizeof(int));
    config_.conv_channels.resize(num_conv_channels);
    for (int i = 0; i < num_conv_channels; ++i) {
        file.read(reinterpret_cast<char*>(&config_.conv_channels[i]), sizeof(int));
    }
    
    // 加载conv_kernels
    int num_conv_kernels;
    file.read(reinterpret_cast<char*>(&num_conv_kernels), sizeof(int));
    config_.conv_kernels.resize(num_conv_kernels);
    for (int i = 0; i < num_conv_kernels; ++i) {
        file.read(reinterpret_cast<char*>(&config_.conv_kernels[i]), sizeof(int));
    }
    
    file.read(reinterpret_cast<char*>(&config_.fc_neurons), sizeof(int));
    file.read(reinterpret_cast<char*>(&config_.dropout_rate), sizeof(float));
    
    // 加载activation字符串
    int activation_len;
    file.read(reinterpret_cast<char*>(&activation_len), sizeof(int));
    char* activation_buf = new char[activation_len + 1];
    file.read(activation_buf, activation_len);
    activation_buf[activation_len] = '\0';
    config_.activation = activation_buf;
    delete[] activation_buf;
    
    file.close();
    
    // 重建网络
    build_network();
    
    // 加载权重
    sequential_->load_from_file(filename + ".weights");
}

void CNN::print_info() const {
    std::cout << "CNN Model Information:" << std::endl;
    std::cout << "======================" << std::endl;
    std::cout << "Configuration:" << std::endl;
    std::cout << "  Input Channels: " << config_.input_channels << std::endl;
    std::cout << "  Num Classes: " << config_.num_classes << std::endl;
    std::cout << "  Conv Channels: [";
    for (size_t i = 0; i < config_.conv_channels.size(); ++i) {
        std::cout << config_.conv_channels[i];
        if (i < config_.conv_channels.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    std::cout << "  Conv Kernels: [";
    for (size_t i = 0; i < config_.conv_kernels.size(); ++i) {
        std::cout << config_.conv_kernels[i];
        if (i < config_.conv_kernels.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    std::cout << "  FC Neurons: " << config_.fc_neurons << std::endl;
    std::cout << "  Dropout Rate: " << config_.dropout_rate << std::endl;
    std::cout << "  Activation: " << config_.activation << std::endl;
    std::cout << std::endl;
    
    if (sequential_) {
        sequential_->print_info();
    }
}

void CNN::set_config(const Config& config) {
    config_ = config;
    build_network();
}

CNN CNN::create_mnist_cnn() {
    Config config;
    config.input_channels = 1;
    config.num_classes = 10;
    config.conv_channels = {32, 64, 128};
    config.conv_kernels = {3, 3, 3};
    config.fc_neurons = 256;
    config.dropout_rate = 0.5f;
    config.activation = "relu";
    
    return CNN(config);
}



} // namespace neural
