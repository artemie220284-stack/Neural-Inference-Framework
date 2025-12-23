#ifndef NEURAL_MODEL_HPP
#define NEURAL_MODEL_HPP

#include "../core/tensor.hpp"
#include <vector>
#include <string>

namespace neural {

    class Model {
    public:
        virtual ~Model() = default;

        // 前向传播
        virtual Tensor forward(const Tensor& input) = 0;

        // 获取模型参数
        virtual std::vector<Tensor> parameters() const = 0;

        // 保存模型
        virtual void save(const std::string& filename) const = 0;

        // 加载模型
        virtual void load(const std::string& filename) = 0;

        // 打印模型信息
        virtual void print_info() const = 0;
    };

} // namespace neural

#endif // NEURAL_MODEL_HPP