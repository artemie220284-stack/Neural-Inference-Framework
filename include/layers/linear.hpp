#ifndef NEURAL_LINEAR_HPP
#define NEURAL_LINEAR_HPP

#include "layer.hpp"

namespace neural {

class Linear : public Layer {
public:
    Linear();
    Linear(std::size_t in_features, std::size_t out_features, bool use_bias = true);
    
    // 前向传播
    Tensor forward(const Tensor& input) override;
    
    // 权重管理
    void load_weights(std::ifstream& file) override;
    void set_weights(const Tensor& weights, const Tensor& bias = Tensor());
    
    // 获取权重
    const Tensor& weights() const { return weights_; }
    const Tensor& bias() const { return bias_; }
    
    // 序列化
    void serialize(std::ofstream& file) const override;
    void deserialize(std::ifstream& file) override;
    
    // 信息
    LayerType type() const override { return LayerType::LINEAR; }
    std::string name() const override { return "Linear"; }
    void print_info() const override;
    
    // 属性
    std::size_t in_features() const { return in_features_; }
    std::size_t out_features() const { return out_features_; }
    bool has_bias() const { return use_bias_; }
    
private:
    void initialize_weights();
    
private:
    std::size_t in_features_;
    std::size_t out_features_;
    bool use_bias_;
    
    Tensor weights_;  // 形状: [out_features, in_features]
    Tensor bias_;     // 形状: [out_features]
};

} // namespace neural

#endif // NEURAL_LINEAR_HPP
