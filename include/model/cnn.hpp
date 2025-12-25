#ifndef NEURAL_CNN_HPP
#define NEURAL_CNN_HPP

#include "model.hpp"
#include "sequential.hpp"
#include "layers/conv2d.hpp"
#include "layers/activation.hpp"
#include "layers/pooling.hpp"
#include "layers/linear.hpp"
#include "layers/batchnorm.hpp"
#include "layers/flatten.hpp"

#include <vector>
#include <memory>

namespace neural {

    class CNN : public Model {
    public:
        struct Config {
            int input_channels = 1;
            int num_classes = 10;

            // 卷积层配置
            std::vector<int> conv_channels = {32, 64, 128};
            std::vector<int> conv_kernels = {3, 3, 3};

            // 全连接层配置
            int fc_neurons = 256;

            // Dropout率
            float dropout_rate = 0.5f;

            // 激活函数
            std::string activation = "relu";
        };

        CNN();
        explicit CNN(const Config& config);
        CNN(int input_channels, int num_classes);

        // Model 接口实现
        Tensor forward(const Tensor& input) override;
        std::vector<Tensor> parameters() const override;
        void save(const std::string& filename) const override;
        void load(const std::string& filename) override;
        void print_info() const override;

        // 配置
        void set_config(const Config& config);
        const Config& config() const { return config_; }

        // 创建MNIST分类CNN
        static CNN create_mnist_cnn();
        Tensor backward(const Tensor& grad_output) {
            return sequential_->backward(grad_output);
        }

        // 获取参数
        std::vector<Tensor> get_parameters() const {
            return sequential_->get_parameters();
        }

        // 获取梯度
        std::vector<Tensor> get_gradients() const {
            return sequential_->get_gradients();
        }

        // 更新参数
        void update_parameters(const std::vector<Tensor>& parameters) {
            sequential_->update_parameters(parameters);
        }

    private:
        void build_network();
        void initialize_with_default_config();
        Config config_;
        std::unique_ptr<Sequential> sequential_;
    };

} // namespace neural

#endif // NEURAL_CNN_HPP