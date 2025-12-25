#include "../include/backend/mnist_cnn_backend.hpp"
#include <iostream>
#include <fstream>
#include <random>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <iomanip>
#include <chrono>
#include "../include/utils/mnist_loader.hpp"
namespace neural {

MNISTCNNBackend::MNISTCNNBackend() {
    // 使用默认配置创建模型
    initialize_model();
}

void MNISTCNNBackend::initialize_model(const CNN::Config& config) {
    model_ = std::make_unique<CNN>(config);

    // 使用Adam优化器
    optimizer_ = std::make_unique<AdamOptimizer>(0.0001f);

    std::cout << "MNIST CNN Backend initialized with configuration:" << std::endl;
    std::cout << "  Input channels: " << config.input_channels << std::endl;
    std::cout << "  Number of classes: " << config.num_classes << std::endl;
    std::cout << "  Convolutional layers: " << config.conv_channels.size() << std::endl;
    std::cout << "  Fully connected neurons: " << config.fc_neurons << std::endl;
}

MNISTCNNBackend::TrainingStats MNISTCNNBackend::train(const MNISTData& train_data,
                                                     const TrainingConfig& config) {
    training_stats_ = TrainingStats();
    current_config_ = config;

    std::cout << "Starting MNIST CNN training..." << std::endl;
    std::cout << "  Training samples: " << train_data.count << std::endl;
    std::cout << "  Epochs: " << config.epochs << std::endl;
    std::cout << "  Batch size: " << config.batch_size << std::endl;
    std::cout << "  Learning rate: " << config.learning_rate << std::endl;
    std::cout << "  Gradient clipping: " << config.gradient_clipping << std::endl;
    std::cout << "  Optimizer: " << config.optimizer << std::endl;

    auto start_time = std::chrono::high_resolution_clock::now();

    // 划分训练集和验证集
    int validation_size = static_cast<int>(train_data.count * config.validation_split);
    int training_size = train_data.count - validation_size;

    std::cout << "  Training set: " << training_size << " samples" << std::endl;
    std::cout << "  Validation set: " << validation_size << " samples" << std::endl;

    // 准备训练数据
    std::vector<Tensor> training_images(train_data.images.begin(),
                                       train_data.images.begin() + training_size);
    std::vector<int> training_labels(train_data.labels.begin(),
                                    train_data.labels.begin() + training_size);

    // 准备验证数据
    std::vector<Tensor> validation_images(train_data.images.begin() + training_size,
                                         train_data.images.end());
    std::vector<int> validation_labels(train_data.labels.begin() + training_size,
                                      train_data.labels.end());

    // 训练循环
    int best_val_accuracy = 0;
    int patience_counter = 0;

    for (int epoch = 0; epoch < config.epochs; ++epoch) {
        auto epoch_start = std::chrono::high_resolution_clock::now();

        std::cout << "\nEpoch " << (epoch + 1) << "/" << config.epochs << std::endl;

        // 训练阶段
        float epoch_loss = 0.0f;
        int epoch_correct = 0;
        int processed_samples = 0;

        // 随机打乱训练数据
        std::vector<int> indices(training_size);
        std::iota(indices.begin(), indices.end(), 0);
        std::random_device rd;
        std::mt19937 g(rd());
        std::shuffle(indices.begin(), indices.end(), g);

        // 批量训练
        for (int batch_start = 0; batch_start < training_size;
             batch_start += config.batch_size) {

            int batch_end = std::min(batch_start + config.batch_size, training_size);
            int batch_size = batch_end - batch_start;

            // 准备批量数据
            std::vector<Tensor> batch_images;
            std::vector<int> batch_labels;

            for (int i = batch_start; i < batch_end; ++i) {
                int idx = indices[i];
                Tensor image = training_images[idx];

                // 数据增强
                if (config.use_data_augmentation) {
                    image = augment_image(image);
                }

                batch_images.push_back(image);
                batch_labels.push_back(training_labels[idx]);
            }

            // 前向传播和损失计算
            Tensor batch_tensor = preprocess_batch(batch_images);
            Tensor target_one_hot = one_hot_encode(batch_labels, 10);

            Tensor predictions = model_->forward(batch_tensor);
            auto [loss_tensor, loss_value] = compute_loss(predictions, target_one_hot);

            // 检查损失是否有效
            if (std::isnan(loss_value) || std::isinf(loss_value)) {
                std::cout << "\nWARNING: Loss is " << (std::isnan(loss_value) ? "NaN" : "Inf")
                          << " at batch " << (batch_start / config.batch_size)
                          << ". Skipping batch." << std::endl;
                continue;
            }

            epoch_loss += loss_value * batch_size;
            processed_samples += batch_size;

            // 计算准确率
            for (int i = 0; i < batch_size; ++i) {
                int predicted = std::max_element(&predictions(i, 0),
                                                &predictions(i, 9)) - &predictions(i, 0);
                if (predicted == batch_labels[i]) {
                    epoch_correct++;
                }
            }

            // ✅ 修正：计算交叉熵损失的梯度
            // 对于 Softmax + CrossEntropy，梯度是 predictions - targets
            Tensor grad_output = predictions;  // 复制预测值
            const DataType* pred_data = predictions.data();
            const DataType* target_data = target_one_hot.data();
            DataType* grad_data = grad_output.data();

            // grad = (predictions - targets) / batch_size
            for (std::size_t i = 0; i < predictions.size(); ++i) {
                grad_data[i] = (pred_data[i] - target_data[i]) / static_cast<DataType>(batch_size);
            }

            // ✅ 修正：执行反向传播
            Tensor grad_loss = model_->backward(grad_output);

            // ✅ 修正：获取梯度和参数
            std::vector<Tensor> parameters = model_->get_parameters();
            std::vector<Tensor> gradients = model_->get_gradients();

            // 检查梯度和参数是否匹配
            if (parameters.size() != gradients.size()) {
                std::cout << "ERROR: Parameters size (" << parameters.size()
                          << ") != Gradients size (" << gradients.size()
                          << ")" << std::endl;
                continue;
            }

            // ✅ 修正：梯度裁剪（防止梯度爆炸）
            if (config.gradient_clipping > 0.0f) {
                for (auto& grad : gradients) {
                    if (grad.empty()) continue;

                    DataType grad_norm = 0.0f;
                    for (std::size_t i = 0; i < grad.size(); ++i) {
                        grad_norm += grad.data()[i] * grad.data()[i];
                    }
                    grad_norm = std::sqrt(grad_norm);

                    if (grad_norm > config.gradient_clipping) {
                        DataType scale = config.gradient_clipping / grad_norm;
                        for (std::size_t i = 0; i < grad.size(); ++i) {
                            grad.data()[i] *= scale;
                        }
                    }
                }
            }

            // ✅ 修正：优化器更新参数
            optimizer_->update(parameters, gradients);

            // ✅ 修正：将更新后的参数设置回模型
            model_->update_parameters(parameters);

            // 进度显示
            if ((batch_start / config.batch_size) % 10 == 0) {
                float progress = static_cast<float>(batch_start) / training_size * 100.0f;
                std::cout << "\r  Training: " << std::fixed << std::setprecision(1)
                         << progress << "% (loss: " << loss_value << ")" << std::flush;
            }
        }

        if (processed_samples == 0) {
            std::cout << "\nWARNING: No valid samples processed in this epoch." << std::endl;
            continue;
        }

        float train_accuracy = static_cast<float>(epoch_correct) / processed_samples * 100.0f;
        float avg_loss = epoch_loss / processed_samples;

        // 验证阶段
        float val_loss = 0.0f;
        int val_correct = 0;

        for (int i = 0; i < validation_size; i += config.batch_size) {
            int batch_end = std::min(i + config.batch_size, validation_size);
            int batch_size = batch_end - i;

            std::vector<Tensor> batch_images(validation_images.begin() + i,
                                            validation_images.begin() + batch_end);
            std::vector<int> batch_labels(validation_labels.begin() + i,
                                         validation_labels.begin() + batch_end);

            Tensor batch_tensor = preprocess_batch(batch_images);
            Tensor target_one_hot = one_hot_encode(batch_labels, 10);

            Tensor predictions = model_->forward(batch_tensor);
            auto [_, loss_value] = compute_loss(predictions, target_one_hot);

            if (std::isnan(loss_value) || std::isinf(loss_value)) {
                continue;
            }

            val_loss += loss_value * batch_size;

            for (int j = 0; j < batch_size; ++j) {
                int predicted = std::max_element(&predictions(j, 0),
                                                &predictions(j, 9)) - &predictions(j, 0);
                if (predicted == batch_labels[j]) {
                    val_correct++;
                }
            }
        }

        float val_accuracy = static_cast<float>(val_correct) / validation_size * 100.0f;
        float avg_val_loss = val_loss / validation_size;

        auto epoch_end = std::chrono::high_resolution_clock::now();
        auto epoch_duration = std::chrono::duration_cast<std::chrono::milliseconds>(
            epoch_end - epoch_start);

        // 保存epoch统计
        TrainingStats::EpochStats epoch_stat;
        epoch_stat.epoch = epoch + 1;
        epoch_stat.loss = avg_loss;
        epoch_stat.accuracy = train_accuracy;
        epoch_stat.val_loss = avg_val_loss;
        epoch_stat.val_accuracy = val_accuracy;
        epoch_stat.duration = epoch_duration;

        training_stats_.epoch_history.push_back(epoch_stat);

        // 显示epoch结果
        std::cout << "\r  Epoch " << (epoch + 1) << " completed in "
                 << epoch_duration.count() << "ms" << std::endl;
        std::cout << "    Training Loss: " << std::fixed << std::setprecision(4)
                 << avg_loss << ", Accuracy: " << train_accuracy << "%" << std::endl;
        std::cout << "    Validation Loss: " << avg_val_loss
                 << ", Accuracy: " << val_accuracy << "%" << std::endl;

        // 早停检查
        if (config.use_early_stopping) {
            if (val_accuracy > best_val_accuracy) {
                best_val_accuracy = val_accuracy;
                patience_counter = 0;
                std::cout << "    ✓ New best validation accuracy!" << std::endl;
            } else {
                patience_counter++;
                std::cout << "    Patience counter: " << patience_counter
                         << "/" << config.patience << std::endl;

                if (patience_counter >= config.patience) {
                    std::cout << "\nEarly stopping triggered after "
                             << (epoch + 1) << " epochs." << std::endl;
                    break;
                }
            }
        }

        // 学习率调度
        if (config.use_lr_scheduler && epoch % config.lr_decay_steps == 0) {
            float new_lr = config.learning_rate *
                          std::pow(config.lr_decay_rate,
                                  epoch / config.lr_decay_steps);
            optimizer_->set_learning_rate(new_lr);
            std::cout << "    Learning rate updated to: " << new_lr << std::endl;
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    training_stats_.training_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time);

    // 计算最终统计
    if (!training_stats_.epoch_history.empty()) {
        training_stats_.training_accuracy = training_stats_.epoch_history.back().accuracy;
        training_stats_.validation_accuracy = training_stats_.epoch_history.back().val_accuracy;
        training_stats_.training_loss = training_stats_.epoch_history.back().loss;
        training_stats_.validation_loss = training_stats_.epoch_history.back().val_loss;
    }

    std::cout << "\nTraining completed in "
              << training_stats_.training_time.count() << "ms" << std::endl;
    std::cout << "Final Training Accuracy: "
              << training_stats_.training_accuracy << "%" << std::endl;
    std::cout << "Final Validation Accuracy: "
              << training_stats_.validation_accuracy << "%" << std::endl;

    return training_stats_;
}

float MNISTCNNBackend::evaluate(const MNISTData& test_data) {
    std::cout << "\nEvaluating model on test data..." << std::endl;
    std::cout << "  Test samples: " << test_data.count << std::endl;

    int correct = 0;
    auto start_time = std::chrono::high_resolution_clock::now();

    // 批量评估
    const int BATCH_SIZE = 64;

    for (int i = 0; i < test_data.count; i += BATCH_SIZE) {
        int batch_end = std::min(i + BATCH_SIZE, static_cast<int>(test_data.count));
        int batch_size = batch_end - i;

        std::vector<Tensor> batch_images(test_data.images.begin() + i,
                                        test_data.images.begin() + batch_end);
        Tensor batch_tensor = preprocess_batch(batch_images);

        Tensor predictions = model_->forward(batch_tensor);

        for (int j = 0; j < batch_size; ++j) {
            int predicted = 0;
            float max_prob = predictions(j, 0);

            for (int k = 1; k < 10; ++k) {
                if (predictions(j, k) > max_prob) {
                    max_prob = predictions(j, k);
                    predicted = k;
                }
            }

            if (predicted == test_data.labels[i + j]) {
                correct++;
            }
        }

        // 进度显示
        if (i % (BATCH_SIZE * 10) == 0) {
            float progress = static_cast<float>(i) / test_data.count * 100.0f;
            std::cout << "\r  Progress: " << std::fixed << std::setprecision(1)
                     << progress << "%" << std::flush;
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    auto inference_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time);

    float accuracy = static_cast<float>(correct) / test_data.count * 100.0f;

    std::cout << "\rEvaluation completed in " << inference_time.count() << "ms" << std::endl;
    std::cout << "Test Accuracy: " << accuracy << "% (" << correct
              << "/" << test_data.count << ")" << std::endl;

    training_stats_.inference_time = inference_time;
    training_stats_.correct_predictions = correct;
    training_stats_.total_samples = test_data.count;

    return accuracy;
}

int MNISTCNNBackend::predict_single(const Tensor& image) {
    // 添加batch维度: [1, 28, 28] -> [1, 1, 28, 28]
    Tensor batch_input = image.reshape({1, 1, 28, 28});

    Tensor predictions = model_->forward(batch_input);

    int predicted = 0;
    float max_prob = predictions(0, 0);

    for (int i = 1; i < 10; ++i) {
        if (predictions(0, i) > max_prob) {
            max_prob = predictions(0, i);
            predicted = i;
        }
    }

    return predicted;
}

std::vector<int> MNISTCNNBackend::predict_batch(const Tensor& images) {
    std::size_t batch_size = images.shape()[0];
    Tensor predictions = model_->forward(images);

    std::vector<int> results(batch_size);

    for (std::size_t i = 0; i < batch_size; ++i) {
        int predicted = 0;
        float max_prob = predictions(i, 0);

        for (int j = 1; j < 10; ++j) {
            if (predictions(i, j) > max_prob) {
                max_prob = predictions(i, j);
                predicted = j;
            }
        }

        results[i] = predicted;
    }

    return results;
}

std::vector<float> MNISTCNNBackend::predict_with_confidence(const Tensor& image) {
    Tensor batch_input = image.reshape({1, 1, 28, 28});
    Tensor predictions = model_->forward(batch_input);

    std::vector<float> confidences(10);
    for (int i = 0; i < 10; ++i) {
        confidences[i] = predictions(0, i);
    }

    return confidences;
}

void MNISTCNNBackend::save_model(const std::string& filename) {
    std::cout << "Saving model to " << filename << "..." << std::endl;
    model_->save(filename);
    std::cout << "Model saved successfully." << std::endl;
}

void MNISTCNNBackend::load_model(const std::string& filename) {
    std::cout << "Loading model from " << filename << "..." << std::endl;
    model_->load(filename);
    std::cout << "Model loaded successfully." << std::endl;
}

void MNISTCNNBackend::print_model_summary() const {
    model_->print_info();
}

MNISTCNNBackend::PerformanceMetrics MNISTCNNBackend::benchmark(int num_samples) {
    std::cout << "\nRunning performance benchmark..." << std::endl;
    std::cout << "  Samples: " << num_samples << std::endl;

    PerformanceMetrics metrics = {0};

    // 创建测试数据
    std::vector<Tensor> test_images(num_samples);
    for (int i = 0; i < num_samples; ++i) {
        test_images[i] = Tensor({1, 28, 28});
        test_images[i].random_uniform(0.0f, 1.0f);
    }

    // 预热
    for (int i = 0; i < 10; ++i) {
        Tensor batch = preprocess_batch(std::vector<Tensor>(test_images.begin(),
                                                          test_images.begin() + 1));
        model_->forward(batch);
    }

    // 基准测试
    const int BATCH_SIZE = 32;
    int iterations = num_samples / BATCH_SIZE;

    auto start_time = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < iterations; ++i) {
        std::vector<Tensor> batch_images(test_images.begin() + i * BATCH_SIZE,
                                        test_images.begin() + (i + 1) * BATCH_SIZE);
        Tensor batch_tensor = preprocess_batch(batch_images);
        model_->forward(batch_tensor);
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    auto total_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time);

    metrics.avg_inference_time = total_time.count() / static_cast<float>(num_samples);
    metrics.fps = 1000.0f / metrics.avg_inference_time;

    std::cout << "Benchmark Results:" << std::endl;
    std::cout << "  Average inference time: " << std::fixed << std::setprecision(2)
              << metrics.avg_inference_time << " ms" << std::endl;
    std::cout << "  FPS: " << std::fixed << std::setprecision(0)
              << metrics.fps << std::endl;

    return metrics;
}

Tensor MNISTCNNBackend::preprocess_batch(const std::vector<Tensor>& images) {
    std::size_t batch_size = images.size();
    if (batch_size == 0) return Tensor();

    // 计算总元素数量
    std::size_t image_size = images[0].size();
    std::size_t total_size = batch_size * image_size;

    // 创建一维向量然后reshape
    std::vector<DataType> batch_data(total_size);

    for (std::size_t i = 0; i < batch_size; ++i) {
        // 验证形状
        NEURAL_ASSERT(images[i].size() == image_size,
                     "Image sizes in batch do not match");

        // 复制数据
        const DataType* src = images[i].data();
        std::copy(src, src + image_size, batch_data.begin() + i * image_size);
    }

    // 创建batch形状
    std::vector<std::size_t> batch_shape = images[0].shape();
    batch_shape.insert(batch_shape.begin(), batch_size);

    return Tensor(batch_shape, std::move(batch_data));
}

Tensor MNISTCNNBackend::augment_image(const Tensor& image) {
    // 简单的数据增强：随机旋转、平移、缩放
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    Tensor augmented = image;

    // 随机水平翻转（50%概率）
    if (dist(gen) > 0.5f) {
        // 实现水平翻转逻辑
        // 这里简化实现
    }

    return augmented;
}

Tensor MNISTCNNBackend::one_hot_encode(const std::vector<int>& labels, int num_classes) {
    std::size_t batch_size = labels.size();
    Tensor encoded(Shape{batch_size, static_cast<std::size_t>(num_classes)});
    encoded.fill(0.0f);

    for (std::size_t i = 0; i < batch_size; ++i) {
        int label = labels[i];
        if (label >= 0 && label < num_classes) {
            encoded(i, label) = 1.0f;
        }
    }

    return encoded;
}

std::vector<int> MNISTCNNBackend::one_hot_decode(const Tensor& encoded) {
    std::size_t batch_size = encoded.shape()[0];
    std::vector<int> labels(batch_size);

    for (std::size_t i = 0; i < batch_size; ++i) {
        int max_idx = 0;
        float max_val = encoded(i, 0);

        for (int j = 1; j < encoded.shape()[1]; ++j) {
            if (encoded(i, j) > max_val) {
                max_val = encoded(i, j);
                max_idx = j;
            }
        }

        labels[i] = max_idx;
    }

    return labels;
}

    std::pair<Tensor, float> MNISTCNNBackend::compute_loss(const Tensor& predictions,
                                                          const Tensor& targets) {
    float loss = 0.0f;
    std::size_t batch_size = predictions.shape()[0];
    std::size_t num_classes = predictions.shape()[1];

    Tensor loss_tensor(Shape{batch_size});

    for (std::size_t i = 0; i < batch_size; ++i) {
        float sample_loss = 0.0f;
        for (std::size_t j = 0; j < num_classes; ++j) {
            if (targets(i, j) > 0.5f) {
                // 使用 clip 防止概率为 0 或太小
                float prob = std::max(predictions(i, j), 1e-12f);
                prob = std::min(prob, 1.0f - 1e-12f);
                sample_loss += -std::log(prob);
            }
        }
        loss_tensor(i) = sample_loss;
        loss += sample_loss;
    }

    loss /= batch_size;
    return {loss_tensor, loss};
}

// ==================== Adam优化器实现 ====================
MNISTCNNBackend::AdamOptimizer::AdamOptimizer(float learning_rate)
    : learning_rate_(learning_rate) {}

void MNISTCNNBackend::AdamOptimizer::initialize_states(const std::vector<Tensor>& parameters) {
    if (states_.size() == parameters.size()) {
        return;  // 已经初始化
    }

    states_.clear();
    states_.reserve(parameters.size());

    for (const auto& param : parameters) {
        ParameterState state;
        state.m = Tensor(param.shape());
        state.v = Tensor(param.shape());
        state.m.fill(0.0f);
        state.v.fill(0.0f);
        states_.push_back(std::move(state));
    }
}

void MNISTCNNBackend::AdamOptimizer::update(std::vector<Tensor>& parameters,
                                           const std::vector<Tensor>& gradients) {
    // 确保参数和梯度数量匹配
    if (parameters.size() != gradients.size()) {
        throw NeuralException("Parameters and gradients size mismatch in Adam optimizer");
    }

    t_++;

    // 初始化状态（如果需要）
    initialize_states(parameters);

    for (std::size_t i = 0; i < parameters.size(); ++i) {
        Tensor& param = parameters[i];
        const Tensor& grad = gradients[i];
        ParameterState& state = states_[i];

        // 验证形状匹配
        if (param.shape() != grad.shape()) {
            throw NeuralException("Parameter and gradient shape mismatch at index " +
                                 std::to_string(i));
        }

        // 计算修正后的学习率
        float m_correction = 1.0f / (1.0f - std::pow(beta1_, t_));
        float v_correction = 1.0f / (1.0f - std::pow(beta2_, t_));

        // 更新每个元素
        for (std::size_t j = 0; j < param.size(); ++j) {
            float g = grad.data()[j];

            // 更新一阶矩估计
            state.m.data()[j] = beta1_ * state.m.data()[j] + (1.0f - beta1_) * g;

            // 更新二阶矩估计
            state.v.data()[j] = beta2_ * state.v.data()[j] + (1.0f - beta2_) * g * g;

            // 计算偏差修正后的估计
            float m_hat = state.m.data()[j] * m_correction;
            float v_hat = state.v.data()[j] * v_correction;

            // 计算更新量
            float update = -learning_rate_ * m_hat / (std::sqrt(v_hat) + epsilon_);

            // 应用更新
            param.data()[j] += update;
        }
    }
}

void MNISTCNNBackend::AdamOptimizer::set_learning_rate(float lr) {
    learning_rate_ = lr;
}

void MNISTCNNBackend::AdamOptimizer::reset() {
    states_.clear();
    t_ = 0;
}

// ==================== TrainingConfig 构造函数 ====================
MNISTCNNBackend::TrainingConfig::TrainingConfig() {
    epochs = 10;
    batch_size = 32;
    learning_rate = 0.0001f;
    validation_split = 0.2f;
    optimizer = "adam";
    use_data_augmentation = false;
    use_early_stopping = true;
    patience = 3;
    use_lr_scheduler = true;
    lr_decay_steps = 3;
    lr_decay_rate = 0.5f;
    gradient_clipping = 1.0f;
}

// ==================== 辅助函数 ====================
void MNISTCNNBackend::check_gradients(const std::vector<Tensor>& gradients) {
    std::cout << "\nGradient statistics:" << std::endl;
    for (std::size_t i = 0; i < gradients.size(); ++i) {
        if (gradients[i].empty()) continue;

        float min_grad = gradients[i].min();
        float max_grad = gradients[i].max();
        float mean_grad = gradients[i].sum() / gradients[i].size();
        float norm = 0.0f;

        for (std::size_t j = 0; j < gradients[i].size(); ++j) {
            float g = gradients[i].data()[j];
            norm += g * g;
        }
        norm = std::sqrt(norm);

        std::cout << "  Gradient " << i << ": min=" << min_grad
                  << ", max=" << max_grad
                  << ", mean=" << mean_grad
                  << ", norm=" << norm << std::endl;
    }
}

void MNISTCNNBackend::check_parameters(const std::vector<Tensor>& parameters) {
    std::cout << "\nParameter statistics:" << std::endl;
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        if (parameters[i].empty()) continue;

        float min_param = parameters[i].min();
        float max_param = parameters[i].max();
        float mean_param = parameters[i].sum() / parameters[i].size();

        std::cout << "  Parameter " << i << ": min=" << min_param
                  << ", max=" << max_param
                  << ", mean=" << mean_param << std::endl;
    }
}


} // namespace neural