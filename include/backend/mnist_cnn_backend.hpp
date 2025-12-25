#ifndef MNIST_CNN_BACKEND_HPP
#define MNIST_CNN_BACKEND_HPP

#include "../include/model/cnn.hpp"
#include "../include/model/sequential.hpp"
#include "../include/core/tensor.hpp"
#include <vector>
#include <string>
#include <chrono>
#include <memory>
#include "utils/mnist_loader.hpp"
namespace neural {


class MNISTCNNBackend {
public:
    // 训练配置
    struct TrainingConfig {
        int epochs = 10;
        int batch_size = 32;
        float learning_rate = 0.0001f;
        float validation_split = 0.2f;
        std::string optimizer = "adam";
        bool use_data_augmentation = false;
        bool use_early_stopping = true;
        int patience = 3;
        bool use_lr_scheduler = true;
        int lr_decay_steps = 3;
        float lr_decay_rate = 0.5f;
        float gradient_clipping = 1.0f;

        TrainingConfig();  // 构造函数声明
    };

    // 训练统计
    struct TrainingStats {
        struct EpochStats {
            int epoch;
            float loss;
            float accuracy;
            float val_loss;
            float val_accuracy;
            std::chrono::milliseconds duration;
        };

        std::vector<EpochStats> epoch_history;
        std::chrono::milliseconds training_time;
        std::chrono::milliseconds inference_time;
        float training_accuracy = 0.0f;
        float validation_accuracy = 0.0f;
        float training_loss = 0.0f;
        float validation_loss = 0.0f;
        int correct_predictions = 0;
        int total_samples = 0;
    };

    // 性能指标
    struct PerformanceMetrics {
        float avg_inference_time;
        float fps;
    };

    // ✅ 移除内部的 MNISTData 定义，使用外部的 neural::MNISTData

    // Adam优化器（作为内部类）
    class AdamOptimizer {
    private:
        struct ParameterState {
            Tensor m;  // 一阶矩估计
            Tensor v;  // 二阶矩估计
        };

        float learning_rate_ = 0.0001f;
        float beta1_ = 0.9f;
        float beta2_ = 0.999f;
        float epsilon_ = 1e-8f;
        int t_ = 0;
        std::vector<ParameterState> states_;

        void initialize_states(const std::vector<Tensor>& parameters);

        float evaluate(const MNISTData& test_data);
    public:
        AdamOptimizer(float learning_rate = 0.0001f);

        void update(std::vector<Tensor>& parameters, const std::vector<Tensor>& gradients);
        void set_learning_rate(float lr);
        void reset();
    };

    MNISTCNNBackend();
    void initialize_model(const CNN::Config& config = CNN::Config());

    // ✅ 使用 neural::MNISTData 而不是 MNISTCNNBackend::MNISTData
    TrainingStats train(const MNISTData& train_data, const TrainingConfig& config);
    float evaluate(const MNISTData& test_data);
    int predict_single(const Tensor& image);
    std::vector<int> predict_batch(const Tensor& images);
    std::vector<float> predict_with_confidence(const Tensor& image);
    void save_model(const std::string& filename);
    void load_model(const std::string& filename);
    void print_model_summary() const;
    PerformanceMetrics benchmark(int num_samples = 1000);

private:
    std::unique_ptr<CNN> model_;
    std::unique_ptr<AdamOptimizer> optimizer_;
    TrainingStats training_stats_;
    TrainingConfig current_config_;

    Tensor preprocess_batch(const std::vector<Tensor>& images);
    Tensor augment_image(const Tensor& image);
    Tensor one_hot_encode(const std::vector<int>& labels, int num_classes);
    std::vector<int> one_hot_decode(const Tensor& encoded);
    std::pair<Tensor, float> compute_loss(const Tensor& predictions, const Tensor& targets);

    void check_gradients(const std::vector<Tensor>& gradients);
    void check_parameters(const std::vector<Tensor>& parameters);
};

} // namespace neural

#endif // MNIST_CNN_BACKEND_HPP