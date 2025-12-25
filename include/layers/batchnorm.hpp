#ifndef NEURAL_BATCHNORM_HPP
#define NEURAL_BATCHNORM_HPP

#include "layer.hpp"
#include "core/tensor.hpp"
namespace neural {

    class BatchNorm : public Layer {
    public:
        BatchNorm();
        explicit BatchNorm(std::size_t num_features, double eps = 1e-5);

        // 前向传播
        Tensor forward(const Tensor& input) override;

        // 权重管理
        void load_weights(std::ifstream& file) override;
        void set_parameters(const Tensor& gamma, const Tensor& beta,
                           const Tensor& running_mean, const Tensor& running_var);

        // 序列化
        void serialize(std::ofstream& file) const override;
        void deserialize(std::ifstream& file) override;

        // 信息
        LayerType type() const override { return LayerType::BATCHNORM; }
        std::string name() const override { return "BatchNorm"; }
        void print_info() const override;

        // 属性
        std::size_t num_features() const { return num_features_; }
        std::vector<Tensor> get_parameters() const override;
        Tensor backward(const Tensor& grad_output) override;
        std::vector<Tensor> get_gradients() const override;
        void update_parameters(const std::vector<Tensor>& deltas) override;
    private:
        void initialize_parameters();
        std::size_t num_features_;
        double eps_;
        bool track_running_stats_;

        // 可学习参数
        Tensor gamma_;
        Tensor beta_;

        // 运行统计量
        Tensor running_mean_;
        Tensor running_var_;

        // 反向传播需要的缓存
        Tensor last_input_;        // 前向传播的输入
        Tensor last_x_norm_;       // 归一化后的值 (x - mean) / sqrt(var + eps)
        DataType last_batch_size_; // 批大小（用于反向传播）

        // 梯度
        Tensor grad_gamma_;
        Tensor grad_beta_;

    };

} // namespace neural

#endif // NEURAL_BATCHNORM_HPP