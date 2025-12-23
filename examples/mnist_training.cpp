#include "../include/neural.h"
#include "../include/backend/mnist_cnn_backend.hpp"
#include <iostream>
#include <string>
#include <iomanip>

#include <iostream>

#include <omp.h>


using namespace neural;

int main() {
    std::cout << "==========================================" << std::endl;
    std::cout << "MNIST CNN Training Example" << std::endl;
    std::cout << "==========================================" << std::endl;
    omp_set_num_threads(18);

    try {
        // 初始化后端
        MNISTCNNBackend backend;
        
        // 加载MNIST数据
        std::cout << "\nLoading MNIST dataset..." << std::endl;
        std::cout << "Max threads: " << omp_get_max_threads() << std::endl;
        std::cout << "Num threads: " << omp_get_num_threads() << std::endl;
        std::cout << "Num procs: " << omp_get_num_procs() << std::endl;
        // 为了快速演示，只使用部分数据
        const int TRAIN_SAMPLES = 10000;  // 实际训练中应该使用全部60000个样本
        const int TEST_SAMPLES = 2000;    // 实际测试中应该使用全部10000个样本
        
        auto train_data = MNISTLoader::load_train(TRAIN_SAMPLES);
        auto test_data = MNISTLoader::load_test(TEST_SAMPLES);
        
        if (train_data.count == 0 || test_data.count == 0) {
            std::cout << "Failed to load MNIST data. Please download the dataset first." << std::endl;
            std::cout << "Run: python scripts/download_mnist.py" << std::endl;
            return 1;
        }
        
        std::cout << "Training data: " << train_data.count << " samples" << std::endl;
        std::cout << "Test data: " << test_data.count << " samples" << std::endl;
        
        // 配置训练参数
        MNISTCNNBackend::TrainingConfig train_config;
        train_config.epochs = 5;           // 为了快速演示，只训练5个epoch
        train_config.batch_size = 64;
        train_config.learning_rate = 0.001f;
        train_config.validation_split = 0.1f;  // 10%训练数据用于验证
        train_config.use_data_augmentation = true;
        train_config.use_early_stopping = true;
        train_config.patience = 2;         // 如果2个epoch没有改进就停止
        
        // 训练模型
        std::cout << "\nStarting training..." << std::endl;
        auto training_stats = backend.train(train_data, train_config);
        
        // 评估模型
        std::cout << "\nEvaluating on test data..." << std::endl;
        float test_accuracy = backend.evaluate(test_data);
        
        // 显示详细训练历史
        std::cout << "\nTraining History:" << std::endl;
        std::cout << "Epoch | Train Acc | Val Acc  | Train Loss | Val Loss | Time (ms)" << std::endl;
        std::cout << "------|-----------|----------|------------|----------|----------" << std::endl;
        
        for (const auto& epoch : training_stats.epoch_history) {
            std::cout << std::setw(5) << epoch.epoch << " | "
                     << std::fixed << std::setprecision(1) << std::setw(8) << epoch.accuracy << "% | "
                     << std::setw(8) << epoch.val_accuracy << "% | "
                     << std::setprecision(4) << std::setw(10) << epoch.loss << " | "
                     << std::setw(8) << epoch.val_loss << " | "
                     << std::setw(9) << epoch.duration.count() << std::endl;
        }
        
        // 保存训练好的模型
        std::cout << "\nSaving trained model..." << std::endl;
        backend.save_model("mnist_cnn_trained.bin");
        
        // 演示推理
        if (test_data.count > 0) {
            std::cout << "\nDemonstrating inference on sample images..." << std::endl;
            
            // 随机选择5个样本进行演示
            std::vector<int> demo_indices = {0, 1, 2, 3, 4};
            
            for (int idx : demo_indices) {
                if (idx < test_data.count) {
                    const auto& image = test_data.images[idx];
                    int true_label = test_data.labels[idx];
                    
                    std::cout << "\nSample " << idx << ":" << std::endl;
                    std::cout << "True label: " << true_label << std::endl;
                    
                    // 预测
                    int predicted = backend.predict_single(image);
                    auto confidences = backend.predict_with_confidence(image);
                    
                    std::cout << "Predicted: " << predicted;
                    if (predicted == true_label) {
                        std::cout << " ✓ Correct!";
                    } else {
                        std::cout << " ✗ Incorrect";
                    }
                    std::cout << std::endl;
                    
                    // 显示前3个最可能的类别
                    std::vector<std::pair<float, int>> sorted_confidences;
                    for (int i = 0; i < 10; ++i) {
                        sorted_confidences.emplace_back(confidences[i], i);
                    }
                    
                    std::sort(sorted_confidences.begin(), sorted_confidences.end(),
                            [](const auto& a, const auto& b) { return a.first > b.first; });
                    
                    std::cout << "Top 3 predictions:" << std::endl;
                    for (int i = 0; i < 3; ++i) {
                        std::cout << "  " << i+1 << ". Class " << sorted_confidences[i].second 
                                 << ": " << std::fixed << std::setprecision(2) 
                                 << sorted_confidences[i].first * 100.0f << "%" << std::endl;
                    }
                }
            }
        }
        
        // 性能基准测试
        std::cout << "\nRunning performance benchmark..." << std::endl;
        auto metrics = backend.benchmark(1000);
        
        std::cout << "\nPerformance Summary:" << std::endl;
        std::cout << "  Final Test Accuracy: " << std::fixed << std::setprecision(2) 
                 << test_accuracy << "%" << std::endl;
        std::cout << "  Training Time: " << training_stats.training_time.count() << "ms" << std::endl;
        std::cout << "  Inference Speed: " << std::fixed << std::setprecision(0) 
                 << metrics.fps << " samples/second" << std::endl;
        std::cout << "  Avg Inference Time: " << metrics.avg_inference_time << " ms" << std::endl;
        
        std::cout << "\n==========================================" << std::endl;
        std::cout << "Training example completed!" << std::endl;
        std::cout << "Model saved to: mnist_cnn_trained.bin" << std::endl;
        std::cout << "==========================================" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "\nError: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
