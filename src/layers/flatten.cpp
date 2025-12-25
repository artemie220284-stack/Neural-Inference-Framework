#include "layers/flatten.hpp"
#include <iostream>
#include "../../include/utils/file_utils.hpp"
namespace neural {

    Flatten::Flatten() {}

    // flatten.cpp
    Tensor Flatten::forward(const Tensor& input) {
        input_shape_ = input.shape();

        // std::cout << "DEBUG Flatten: input shape = [";
        // for (auto s : input_shape_) std::cout << s << " ";
        // std::cout << "]" << std::endl;

        // 处理4D输入（卷积层输出）
        if (input.ndim() == 4) {
            std::size_t batch_size = input.shape()[0];
            std::size_t h = input.shape()[1];
            std::size_t w = input.shape()[2];
            std::size_t c = input.shape()[3];
            std::size_t flattened_size = h * w * c;

            // std::cout << "DEBUG Flatten: 4D->2D: ["
            //           << batch_size << "×" << h << "×" << w << "×" << c
            //           << "] -> [" << batch_size << "×" << flattened_size << "]" << std::endl;

            return input.reshape({batch_size, flattened_size});
        }

        // 处理3D输入（无batch或特殊情况）
        if (input.ndim() == 3) {
            std::size_t batch_size = 1;  // 假设没有batch维度
            std::size_t flattened_size = input.size();

            // std::cout << "DEBUG Flatten: 3D->2D: size=" << flattened_size << std::endl;

            return input.reshape({batch_size, flattened_size});
        }

        // 处理2D输入（已经正确）
        if (input.ndim() == 2) {
            // std::cout << "DEBUG Flatten: already 2D" << std::endl;
            return input;
        }

        // 其他情况：使用原始flatten方法
        // std::cout << "DEBUG Flatten: using default flatten" << std::endl;
        return input.flatten();
    }

    void Flatten::serialize(std::ofstream& file) const {
        FileUtils::write_binary<int>(file, static_cast<int>(LayerType::FLATTEN));
        // 展平层没有需要保存的参数
    }

    void Flatten::deserialize(std::ifstream& file) {
        // 展平层没有需要加载的参数
    }

    void Flatten::print_info() const {
        std::cout << "Flatten Layer" << std::endl;
        if (!input_shape_.empty()) {
            std::cout << "  Input shape: ";
            for (auto s : input_shape_) std::cout << s << " ";
            std::cout << std::endl;

            // 计算输出大小
            std::size_t output_size = 1;
            for (auto s : input_shape_) output_size *= s;
            std::cout << "  Output size: " << output_size << std::endl;
        }
    }
    Tensor Flatten::backward(const Tensor& grad_output) {
        // 展平的反向传播：将梯度reshape回输入形状
        NEURAL_ASSERT(!input_shape_.empty(), "No input shape saved for backward");
        return grad_output.reshape(input_shape_);
    }

    std::vector<Tensor> Flatten::get_gradients() const {
        // 展平层没有参数，所以返回空向量
        return {};
    }

    void Flatten::update_parameters(const std::vector<Tensor>& deltas) {
        // 展平层没有参数需要更新
    }
} // namespace neural