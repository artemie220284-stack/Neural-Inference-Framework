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
    private:
        void initialize_parameters();

    private:
        std::size_t num_features_;
        double eps_;
        bool track_running_stats_;  // 推理时使用running statistics

        // 可学习参数
        Tensor gamma_;      // 缩放参数
        Tensor beta_;       // 平移参数

        // 运行统计量（在训练中更新，推理中使用）
        Tensor running_mean_;
        Tensor running_var_;
    };

} // namespace neural

#endif // NEURAL_BATCHNORM_HPP