#include "../../include/layers/layer.hpp"
#include "../../include/layers/linear.hpp"
#include "../../include/layers/conv2d.hpp"
#include "../../include/layers/activation.hpp"
#include "../../include/layers/pooling.hpp"
#include "../../include/layers/batchnorm.hpp"
#include "../../include/layers/flatten.hpp"

namespace neural {

    std::unique_ptr<Layer> create_layer(LayerType type) {
        switch (type) {
            case LayerType::LINEAR:
                return std::make_unique<Linear>();
            case LayerType::CONV2D:
                return std::make_unique<Conv2D>();
            case LayerType::RELU:
                return std::make_unique<ReLU>();
            case LayerType::SOFTMAX:
                return std::make_unique<Softmax>();
            case LayerType::MAXPOOL: {
                auto pool = std::make_unique<MaxPool2D>();
                // 可以在这里设置优化参数
                return pool;
            }
            case LayerType::BATCHNORM:
                return std::make_unique<BatchNorm>();
            case LayerType::FLATTEN:
                return std::make_unique<Flatten>();
            default:
                throw NeuralException("Unknown layer type");
        }
    }

std::unique_ptr<Layer> create_layer_from_file(std::ifstream& file) {
    // 读取层类型
    int type_int;
    file.read(reinterpret_cast<char*>(&type_int), sizeof(type_int));
    LayerType type = static_cast<LayerType>(type_int);
    
    // 创建层
    auto layer = create_layer(type);
    
    // 反序列化层
    layer->deserialize(file);
    
    return layer;
}
    std::vector<Tensor> Linear::get_parameters() const {
    std::vector<Tensor> params;
    params.push_back(weights_);
    if (use_bias_ && !bias_.empty()) {
        params.push_back(bias_);
    }
    return params;
}

} // namespace neural
