#ifndef NEURAL_MNIST_CNN_BACKEND_HPP
#define NEURAL_MNIST_CNN_BACKEND_HPP

#include "../model/cnn.hpp"
#include "../utils/mnist_loader.hpp"
#include "../model/sequential.hpp"
#include "../core/tensor.hpp"
#include <memory>
#include <string>
#include <vector>
#include <chrono>

namespace neural {

class MNISTCNNBackend {
public:
    struct TrainingConfig {
        int epochs = 10;
        int batch_size = 32;
        float learning_rate = 0.001f;
        float validation_split = 0.2f;
        bool use_data_augmentation = true;
        bool use_early_stopping = false;
        int patience = 5;
        
        // 优化器配置
        std::string optimizer = "adam";
        float weight_decay = 0.0001f;
        
        // 学习率调度
        bool use_lr_scheduler = true;
        float lr_decay_rate = 0.95f;
        int lr_decay_steps = 1000;
    };

    struct TrainingStats {
        int total_samples = 0;
        int correct_predictions = 0;
        float training_loss = 0.0f;
        float validation_loss = 0.0f;
        float training_accuracy = 0.0f;
        float validation_accuracy = 0.0f;
        std::chrono::milliseconds training_time;
        std::chrono::milliseconds inference_time;
        
        // 每个epoch的统计
        struct EpochStats {
            int epoch;
            float loss;
            float accuracy;
            float val_loss;
            float val_accuracy;
            std::chrono::milliseconds duration;
        };
        std::vector<EpochStats> epoch_history;
    };

    MNISTCNNBackend();
    
    // 初始化模型
    void initialize_model(const CNN::Config& config = CNN::Config());
    
    // 训练模型
    TrainingStats train(const MNISTData& train_data);
    TrainingStats train(const MNISTData& train_data, const TrainingConfig& config);
    
    // 评估模型
    float evaluate(const MNISTData& test_data);
    
    // 单张图片预测
    int predict_single(const Tensor& image);
    
    // 批量预测
    std::vector<int> predict_batch(const Tensor& images);
    
    // 获取预测置信度
    std::vector<float> predict_with_confidence(const Tensor& image);
    
    // 模型持久化
    void save_model(const std::string& filename);
    void load_model(const std::string& filename);
    
    // 模型信息
    void print_model_summary() const;
    
    // 获取模型
    const CNN& get_model() const { return *model_; }
    CNN& get_model() { return *model_; }
    
    // 性能分析
    struct PerformanceMetrics {
        float fps;                 // 每秒处理帧数
        float avg_inference_time;  // 平均推理时间(ms)
        float memory_usage_mb;     // 内存使用(MB)
        float model_size_mb;       // 模型大小(MB)
    };
    
    PerformanceMetrics benchmark(int num_samples = 1000);
    
private:
    // 训练辅助函数
    Tensor forward_with_loss(const Tensor& input, const Tensor& target);
    std::pair<Tensor, float> compute_loss(const Tensor& predictions, 
                                         const Tensor& targets);
    void update_parameters(const Tensor& gradients);
    
    // 数据预处理
    Tensor preprocess_batch(const std::vector<Tensor>& images);
    Tensor augment_image(const Tensor& image);
    
    // 标签处理
    Tensor one_hot_encode(const std::vector<int>& labels, int num_classes);
    std::vector<int> one_hot_decode(const Tensor& encoded);
    
    // 优化器
    class Optimizer {
    public:
        virtual ~Optimizer() = default;
        virtual void update(std::vector<Tensor>& parameters, 
                           const std::vector<Tensor>& gradients) = 0;
        virtual void set_learning_rate(float lr) = 0;
    };
    
    class AdamOptimizer : public Optimizer {
    private:
        float learning_rate_;
        float beta1_ = 0.9f;
        float beta2_ = 0.999f;
        float epsilon_ = 1e-8f;
        int t_ = 0;
        
        struct ParameterState {
            Tensor m;  // 一阶矩估计
            Tensor v;  // 二阶矩估计
        };
        std::vector<ParameterState> states_;
        
    public:
        AdamOptimizer(float lr = 0.001f) : learning_rate_(lr) {}
        
        void update(std::vector<Tensor>& parameters, 
                   const std::vector<Tensor>& gradients) override;
        void set_learning_rate(float lr) override { learning_rate_ = lr; }
    };
    
private:
    std::unique_ptr<CNN> model_;
    std::unique_ptr<Optimizer> optimizer_;
    TrainingConfig current_config_;
    TrainingStats training_stats_;
};

} // namespace neural

#endif // NEURAL_MNIST_CNN_BACKEND_HPP
