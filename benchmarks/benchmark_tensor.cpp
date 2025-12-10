#include "../include/neural.h"
#include <iostream>
#include <chrono>
#include <vector>
#include <iomanip>
#include <cmath>
#include "../include/core/tensor.hpp"
#include "../include/core/common.hpp"
#include <functional>
/**
 * @brief Tensor操作性能基准测试
 * 
 * 这个基准测试用于评估Tensor类各种操作的性能，
 * 包括创建、访问、数学运算、矩阵乘法等。
 */

using namespace neural;

// 基准测试配置
struct BenchmarkConfig {
    std::string name;
    std::function<void()> setup;
    std::function<void()> operation;
    int iterations;
    int warmup_iterations;
    
    // 修改构造函数，支持更多类型的函数对象
    template<typename SetupFunc, typename OpFunc>
    BenchmarkConfig(const std::string& n, SetupFunc s, OpFunc op,
                   int iter = 100, int warmup = 10)
        : name(n),
          setup(std::move(s)),
          operation(std::move(op)),
          iterations(iter),
          warmup_iterations(warmup) {}

    // 添加一个不带setup函数的版本
    template<typename OpFunc>
    BenchmarkConfig(const std::string& n, OpFunc op,
                   int iter = 100, int warmup = 10)
        : name(n),
          setup(nullptr),
          operation(std::move(op)),
          iterations(iter),
          warmup_iterations(warmup) {}
};

// 基准测试运行器
class BenchmarkRunner {
private:
    std::vector<BenchmarkConfig> benchmarks;
    
public:
    void add_benchmark(const BenchmarkConfig& config) {
        benchmarks.push_back(config);
    }
    
    void run_all() {
        std::cout << "==========================================" << std::endl;
        std::cout << "Tensor Operations Benchmark Suite" << std::endl;
        std::cout << "==========================================" << std::endl;
        
        for (const auto& benchmark : benchmarks) {
            run_benchmark(benchmark);
        }
        
        std::cout << "==========================================" << std::endl;
        std::cout << "All benchmarks completed!" << std::endl;
        std::cout << "==========================================" << std::endl;
    }
    
private:
    void run_benchmark(const BenchmarkConfig& config) {
        std::cout << "\nBenchmark: " << config.name << std::endl;
        std::cout << "Iterations: " << config.iterations << std::endl;
        
        // 预热
        if (config.setup) config.setup();
        for (int i = 0; i < config.warmup_iterations; ++i) {
            config.operation();
        }
        
        // 运行基准测试
        if (config.setup) config.setup();
        
        auto start = std::chrono::high_resolution_clock::now();
        
        for (int i = 0; i < config.iterations; ++i) {
            config.operation();
        }
        
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        
        // 计算统计信息
        double total_time_ms = duration.count() / 1000.0;
        double avg_time_us = duration.count() / static_cast<double>(config.iterations);
        double ops_per_second = config.iterations / (total_time_ms / 1000.0);
        
        // 输出结果
        std::cout << "  Total time: " << std::fixed << std::setprecision(2) 
                  << total_time_ms << " ms" << std::endl;
        std::cout << "  Average time: " << std::fixed << std::setprecision(2)
                  << avg_time_us << " us/op" << std::endl;
        std::cout << "  Throughput: " << std::fixed << std::setprecision(0)
                  << ops_per_second << " ops/sec" << std::endl;
    }
};

// 基准测试用例

// 1. Tensor创建基准测试
void benchmark_tensor_creation() {
    BenchmarkRunner runner;
    
    // 测试不同形状的Tensor创建
    runner.add_benchmark(BenchmarkConfig(
        "Create small tensor (10x10)",
        []() {},  // 无设置
        []() {
            Tensor t({10, 10});
        },
        10000
    ));
    
    runner.add_benchmark(BenchmarkConfig(
        "Create medium tensor (100x100)",
        []() {},
        []() {
            Tensor t({100, 100});
        },
        1000
    ));
    
    runner.add_benchmark(BenchmarkConfig(
        "Create large tensor (1000x1000)",
        []() {},
        []() {
            Tensor t({1000, 1000});
        },
        100
    ));
    
    runner.add_benchmark(BenchmarkConfig(
        "Create 4D tensor (32x3x224x224) - typical image batch",
        []() {},
        []() {
            Tensor t({32, 3, 224, 224});
        },
        10
    ));
    
    runner.run_all();
}

// 2. Tensor访问基准测试
void benchmark_tensor_access() {
    BenchmarkRunner runner;
    
    // 测试不同方式的Tensor访问
    Tensor small_tensor({100, 100});
    small_tensor.random_uniform(0.0f, 1.0f);
    
    Tensor medium_tensor({500, 500});
    medium_tensor.random_uniform(0.0f, 1.0f);
    
    runner.add_benchmark(BenchmarkConfig(
        "Sequential access (100x100)",
        [&]() {},
        [&]() {
            for (int i = 0; i < 100; ++i) {
                for (int j = 0; j < 100; ++j) {
                    volatile float val = small_tensor(i, j);  // volatile防止优化
                }
            }
        },
        1000
    ));
    
    runner.add_benchmark(BenchmarkConfig(
        "Random access (100x100)",
        [&]() {},
        [&]() {
            for (int k = 0; k < 10000; ++k) {
                int i = k % 100;
                int j = (k * 7) % 100;  // 伪随机访问模式
                volatile float val = small_tensor(i, j);
            }
        },
        100
    ));
    
    runner.add_benchmark(BenchmarkConfig(
        "1D indexing (100x100)",
        [&]() {},
        [&]() {
            for (int i = 0; i < 10000; ++i) {
                volatile float val = small_tensor[i];
            }
        },
        1000
    ));
    
    runner.run_all();
}

// 3. 数学运算基准测试
void benchmark_math_operations() {
    BenchmarkRunner runner;
    
    // 创建测试Tensor
    Tensor a({100, 100});
    Tensor b({100, 100});
    a.random_uniform(0.0f, 1.0f);
    b.random_uniform(0.0f, 1.0f);
    
    Tensor c({200, 200});
    Tensor d({200, 200});
    c.random_uniform(0.0f, 1.0f);
    d.random_uniform(0.0f, 1.0f);
    
    runner.add_benchmark(BenchmarkConfig(
        "Element-wise addition (100x100)",
        [&]() {},
        [&]() {
            volatile Tensor result = a + b;
        },
        1000
    ));
    
    runner.add_benchmark(BenchmarkConfig(
        "Element-wise multiplication (100x100)",
        [&]() {},
        [&]() {
            volatile Tensor result = a * b;
        },
        1000
    ));
    
    runner.add_benchmark(BenchmarkConfig(
        "Element-wise addition (200x200)",
        [&]() {},
        [&]() {
            volatile Tensor result = c + d;
        },
        500
    ));
    
    runner.add_benchmark(BenchmarkConfig(
        "ReLU activation (100x100)",
        [&]() {},
        [&]() {
            volatile Tensor result = a.relu();
        },
        1000
    ));
    
    runner.add_benchmark(BenchmarkConfig(
        "Softmax activation (1000 elements)",
        []() {
            Tensor t({1000});
            t.random_uniform(-2.0f, 2.0f);
            return;
        },
        [&]() {
            Tensor t({1000});
            t.random_uniform(-2.0f, 2.0f);
            volatile Tensor result = t.softmax();
        },
        500
    ));
    
    runner.run_all();
}

// 4. 矩阵乘法基准测试
void benchmark_matrix_multiplication() {
    BenchmarkRunner runner;
    
    // 不同大小的矩阵乘法
    Tensor small_a({50, 50});
    Tensor small_b({50, 50});
    small_a.random_uniform(0.0f, 1.0f);
    small_b.random_uniform(0.0f, 1.0f);
    
    Tensor medium_a({200, 200});
    Tensor medium_b({200, 200});
    medium_a.random_uniform(0.0f, 1.0f);
    medium_b.random_uniform(0.0f, 1.0f);
    
    Tensor large_a({500, 500});
    Tensor large_b({500, 500});
    large_a.random_uniform(0.0f, 1.0f);
    large_b.random_uniform(0.0f, 1.0f);
    
    runner.add_benchmark(BenchmarkConfig(
        "Matrix multiplication (50x50)",
        [&]() {},
        [&]() {
            volatile Tensor result = small_a.matmul(small_b);
        },
        500
    ));
    
    runner.add_benchmark(BenchmarkConfig(
        "Matrix multiplication (200x200)",
        [&]() {},
        [&]() {
            volatile Tensor result = medium_a.matmul(medium_b);
        },
        100
    ));
    
    runner.add_benchmark(BenchmarkConfig(
        "Matrix multiplication (500x500)",
        [&]() {},
        [&]() {
            volatile Tensor result = large_a.matmul(large_b);
        },
        10
    ));
    
    // 非方阵乘法
    Tensor a_tall({1000, 100});
    Tensor b_wide({100, 1000});
    a_tall.random_uniform(0.0f, 1.0f);
    b_wide.random_uniform(0.0f, 1.0f);
    
    runner.add_benchmark(BenchmarkConfig(
        "Non-square matrix multiplication (1000x100) * (100x1000)",
        [&]() {},
        [&]() {
            volatile Tensor result = a_tall.matmul(b_wide);
        },
        50
    ));
    
    runner.run_all();
}

// 5. 形状操作基准测试
void benchmark_shape_operations() {
    BenchmarkRunner runner;
    
    Tensor original({100, 100, 10});
    original.random_uniform(0.0f, 1.0f);
    
    runner.add_benchmark(BenchmarkConfig(
        "Reshape operation (100x100x10 -> 1000x100)",
        [&]() {},
        [&]() {
            volatile Tensor result = original.reshape({1000, 100});
        },
        1000
    ));
    
    runner.add_benchmark(BenchmarkConfig(
        "Flatten operation (100x100x10 -> 100000)",
        [&]() {},
        [&]() {
            volatile Tensor result = original.flatten();
        },
        1000
    ));
    
    Tensor matrix({100, 200});
    matrix.random_uniform(0.0f, 1.0f);
    
    runner.add_benchmark(BenchmarkConfig(
        "Transpose operation (100x200 -> 200x100)",
        [&]() {},
        [&]() {
            volatile Tensor result = matrix.transpose();
        },
        500
    ));
    
    runner.run_all();
}

// 6. 内存操作基准测试
void benchmark_memory_operations() {
    BenchmarkRunner runner;
    
    Tensor src({100, 100});
    src.random_uniform(0.0f, 1.0f);
    
    runner.add_benchmark(BenchmarkConfig(
        "Tensor copy construction",
        [&]() {},
        [&]() {
            volatile Tensor copy = src;
        },
        1000
    ));
    
    runner.add_benchmark(BenchmarkConfig(
        "Tensor move construction",
        [&]() {
            Tensor temp({100, 100});
            temp.random_uniform(0.0f, 1.0f);
        },
        [&]() {
            Tensor temp({100, 100});
            temp.random_uniform(0.0f, 1.0f);
            volatile Tensor moved = std::move(temp);
        },
        1000
    ));
    
    // 序列化/反序列化基准测试
    Tensor to_serialize({50, 50});
    to_serialize.random_uniform(0.0f, 1.0f);
    
    runner.add_benchmark(BenchmarkConfig(
        "Tensor serialization (50x50)",
        [&]() {},
        [&]() {
            to_serialize.save_to_file("benchmark_temp.bin");
        },
        100
    ));
    
    runner.add_benchmark(BenchmarkConfig(
        "Tensor deserialization (50x50)",
        [&]() {
            to_serialize.save_to_file("benchmark_temp.bin");
        },
        [&]() {
            volatile Tensor loaded = Tensor::load_from_file("benchmark_temp.bin");
        },
        100
    ));
    
    // 清理临时文件
    std::remove("benchmark_temp.bin");
    
    runner.run_all();
}

// 7. 综合基准测试：模拟神经网络层
void benchmark_neural_network_layer() {
    BenchmarkRunner runner;
    
    // 模拟一个典型神经网络层的计算
    // 输入: [batch_size, input_features]
    // 权重: [output_features, input_features]
    // 输出: [batch_size, output_features]
    
    const int BATCH_SIZE = 32;
    const int INPUT_FEATURES = 512;
    const int OUTPUT_FEATURES = 256;
    
    Tensor input({BATCH_SIZE, INPUT_FEATURES});
    Tensor weights({OUTPUT_FEATURES, INPUT_FEATURES});
    Tensor bias({OUTPUT_FEATURES});
    
    input.random_uniform(-1.0f, 1.0f);
    weights.random_uniform(-0.1f, 0.1f);
    bias.random_uniform(-0.1f, 0.1f);
    
    runner.add_benchmark(BenchmarkConfig(
        "Neural network layer forward pass (32x512 -> 32x256)",
        [&]() {},
        [&]() {
            // 手动实现矩阵乘法 + 偏置，模拟Linear层
            Tensor output({BATCH_SIZE, OUTPUT_FEATURES});
            
            for (int b = 0; b < BATCH_SIZE; ++b) {
                for (int o = 0; o < OUTPUT_FEATURES; ++o) {
                    float sum = 0.0f;
                    for (int i = 0; i < INPUT_FEATURES; ++i) {
                        sum += input(b, i) * weights(o, i);
                    }
                    output(b, o) = sum + bias(o);
                }
            }
            
            volatile Tensor result = output;
        },
        100
    ));
    
    runner.add_benchmark(BenchmarkConfig(
        "Neural network layer with ReLU (32x512 -> 32x256)",
        [&]() {},
        [&]() {
            // 矩阵乘法 + 偏置 + ReLU
            Tensor output({BATCH_SIZE, OUTPUT_FEATURES});
            
            for (int b = 0; b < BATCH_SIZE; ++b) {
                for (int o = 0; o < OUTPUT_FEATURES; ++o) {
                    float sum = 0.0f;
                    for (int i = 0; i < INPUT_FEATURES; ++i) {
                        sum += input(b, i) * weights(o, i);
                    }
                    float value = sum + bias(o);
                    output(b, o) = std::max(value, 0.0f);  // ReLU
                }
            }
            
            volatile Tensor result = output;
        },
        100
    ));
    
    runner.run_all();
}

int main() {
    std::cout << "==========================================" << std::endl;
    std::cout << "COMPREHENSIVE TENSOR OPERATIONS BENCHMARK" << std::endl;
    std::cout << "==========================================" << std::endl;
    
    try {
        // 运行所有基准测试
        std::cout << "\n1. Tensor Creation Benchmarks" << std::endl;
        benchmark_tensor_creation();
        
        std::cout << "\n2. Tensor Access Benchmarks" << std::endl;
        benchmark_tensor_access();
        
        std::cout << "\n3. Math Operations Benchmarks" << std::endl;
        benchmark_math_operations();
        
        std::cout << "\n4. Matrix Multiplication Benchmarks" << std::endl;
        benchmark_matrix_multiplication();
        
        std::cout << "\n5. Shape Operations Benchmarks" << std::endl;
        benchmark_shape_operations();
        
        std::cout << "\n6. Memory Operations Benchmarks" << std::endl;
        benchmark_memory_operations();
        
        std::cout << "\n7. Neural Network Layer Benchmarks" << std::endl;
        benchmark_neural_network_layer();
        
        std::cout << "\n==========================================" << std::endl;
        std::cout << "All benchmarks completed successfully!" << std::endl;
        std::cout << "==========================================" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "\nError during benchmark: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
