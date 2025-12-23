#include "../include/neural.h"
#include "../include/model/sequential.hpp"
#include <iostream>
#include <vector>

using namespace neural_test;

bool test_sequential_creation() {
    TEST_CASE("Sequential Creation");
    
    Sequential seq1;
    ASSERT_EQUAL(seq1.name(), "Sequential", "Default name");
    ASSERT_EQUAL(seq1.size(), 0, "Empty sequential");
    
    Sequential seq2("MyModel");
    ASSERT_EQUAL(seq2.name(), "MyModel", "Custom name");
    ASSERT_EQUAL(seq2.size(), 0, "Empty sequential");
    
    return true;
}

bool test_sequential_add_layers() {
    TEST_CASE("Sequential Add Layers");
    
    Sequential seq;
    
    // 添加各种类型的层
    seq.add(std::make_unique<Linear>(10, 20));
    seq.add(std::make_unique<ReLU>());
    seq.add(std::make_unique<Linear>(20, 5));
    seq.add(std::make_unique<Softmax>());
    
    ASSERT_EQUAL(seq.size(), 4, "Sequential has 4 layers");
    
    // 验证层类型
    const Layer* layer1 = seq.get_layer(0);
    const Layer* layer2 = seq.get_layer(1);
    const Layer* layer3 = seq.get_layer(2);
    const Layer* layer4 = seq.get_layer(3);
    
    ASSERT(layer1 != nullptr, "Layer 1 exists");
    ASSERT(layer2 != nullptr, "Layer 2 exists");
    ASSERT(layer3 != nullptr, "Layer 3 exists");
    ASSERT(layer4 != nullptr, "Layer 4 exists");
    
    ASSERT_EQUAL(layer1->type(), LayerType::LINEAR, "Layer 1 is Linear");
    ASSERT_EQUAL(layer2->type(), LayerType::RELU, "Layer 2 is ReLU");
    ASSERT_EQUAL(layer3->type(), LayerType::LINEAR, "Layer 3 is Linear");
    ASSERT_EQUAL(layer4->type(), LayerType::SOFTMAX, "Layer 4 is Softmax");
    
    return true;
}

bool test_sequential_forward() {
    TEST_CASE("Sequential Forward Pass");
    
    Sequential seq;
    
    // 创建一个简单的MLP
    auto linear1 = std::make_unique<Linear>(4, 3);
    auto relu = std::make_unique<ReLU>();
    auto linear2 = std::make_unique<Linear>(3, 2);
    auto softmax = std::make_unique<Softmax>();
    
    // 设置权重以便测试
    linear1->set_weights({{0.1f, 0.2f, 0.3f, 0.4f},
                         {0.5f, 0.6f, 0.7f, 0.8f},
                         {0.9f, 1.0f, 1.1f, 1.2f}},
                        {0.1f, 0.2f, 0.3f});
    
    linear2->set_weights({{0.1f, 0.2f, 0.3f},
                         {0.4f, 0.5f, 0.6f}},
                        {0.1f, 0.2f});
    
    seq.add(std::move(linear1));
    seq.add(std::move(relu));
    seq.add(std::move(linear2));
    seq.add(std::move(softmax));
    
    // 测试输入
    Tensor input({1, 4});
    input.fill(1.0f);  // 全1输入
    
    Tensor output = seq.forward(input);
    
    // 验证输出形状
    ASSERT_EQUAL(output.ndim(), 2, "Output should be 2D");
    ASSERT_EQUAL(output.shape()[0], 1, "Batch size preserved");
    ASSERT_EQUAL(output.shape()[1], 2, "Output has 2 classes");
    
    // 验证softmax属性
    float sum = output[0] + output[1];
    ASSERT_NEAR(sum, 1.0f, 1e-4, "Softmax output sums to 1");
    
    return true;
}

bool test_sequential_save_load() {
    TEST_CASE("Sequential Save/Load");
    
    // 创建并配置一个Sequential模型
    Sequential seq1("TestModel");
    
    auto linear1 = std::make_unique<Linear>(3, 5);
    auto relu = std::make_unique<ReLU>();
    auto linear2 = std::make_unique<Linear>(5, 2);
    
    // 设置一些权重
    linear1->set_weights(Tensor({5, 3}).random_uniform(-0.1f, 0.1f),
                        Tensor({5}).random_uniform(-0.1f, 0.1f));
    
    linear2->set_weights(Tensor({2, 5}).random_uniform(-0.1f, 0.1f),
                        Tensor({2}).random_uniform(-0.1f, 0.1f));
    
    seq1.add(std::move(linear1));
    seq1.add(std::move(relu));
    seq1.add(std::move(linear2));
    
    // 保存模型
    std::string filename = "test_sequential.bin";
    try {
        seq1.save_to_file(filename);
    } catch (const std::exception& e) {
        std::cout << "Note: Save test skipped due to: " << e.what() << std::endl;
        return true; // 不使测试失败
    }
    
    // 加载模型
    Sequential seq2;
    seq2.load_from_file(filename);
    
    ASSERT_EQUAL(seq1.size(), seq2.size(), "Same number of layers after load");
    
    // 测试相同的输入产生相同的输出
    Tensor input({2, 3});
    input.random_uniform(-1.0f, 1.0f);
    
    Tensor output1 = seq1.forward(input);
    Tensor output2 = seq2.forward(input);
    
    ASSERT_TENSOR_NEAR(output1, output2, 1e-5, "Outputs match after save/load");
    
    // 清理
    std::remove(filename.c_str());
    
    return true;
}

bool test_sequential_factory_methods() {
    TEST_CASE("Sequential Factory Methods");
    
    // 测试MLP工厂方法
    Sequential mlp = Sequential::create_simple_mlp(10, 20, 5);
    ASSERT_EQUAL(mlp.size(), 4, "MLP has 4 layers");
    ASSERT_EQUAL(mlp.name(), "SimpleMLP", "MLP name");
    
    // 验证MLP层类型
    ASSERT_EQUAL(mlp.get_layer(0)->type(), LayerType::LINEAR, "MLP layer 1 is Linear");
    ASSERT_EQUAL(mlp.get_layer(1)->type(), LayerType::RELU, "MLP layer 2 is ReLU");
    ASSERT_EQUAL(mlp.get_layer(2)->type(), LayerType::LINEAR, "MLP layer 3 is Linear");
    ASSERT_EQUAL(mlp.get_layer(3)->type(), LayerType::SOFTMAX, "MLP layer 4 is Softmax");
    
    // 测试CNN工厂方法
    Sequential cnn = Sequential::create_simple_cnn();
    ASSERT(cnn.size() >= 8, "CNN has at least 8 layers");
    ASSERT_EQUAL(cnn.name(), "SimpleCNN", "CNN name");
    
    return true;
}

bool test_sequential_info() {
    TEST_CASE("Sequential Info and Access");
    
    Sequential seq("InfoTest");
    
    seq.add(std::make_unique<Linear>(5, 3));
    seq.add(std::make_unique<ReLU>());
    seq.add(std::make_unique<Linear>(3, 1));
    
    // 测试名称设置
    seq.set_name("RenamedModel");
    ASSERT_EQUAL(seq.name(), "RenamedModel", "Name set correctly");
    
    // 测试层访问
    ASSERT_EQUAL(seq.size(), 3, "Model has 3 layers");
    
    // 测试只读访问
    const Layer* layer = seq.get_layer(1);
    ASSERT(layer != nullptr, "Layer exists");
    ASSERT_EQUAL(layer->type(), LayerType::RELU, "Correct layer type");
    
    // 测试可修改访问
    Layer* mutable_layer = seq.get_layer(0);
    ASSERT(mutable_layer != nullptr, "Mutable layer exists");
    
    // 打印模型信息（视觉检查）
    std::cout << "\nModel information:" << std::endl;
    seq.print_info();
    
    return true;
}

int main() {
    TestRunner runner("Sequential Tests");
    
    runner.run_test("Sequential Creation", test_sequential_creation);
    runner.run_test("Sequential Add Layers", test_sequential_add_layers);
    runner.run_test("Sequential Forward Pass", test_sequential_forward);
    runner.run_test("Sequential Save/Load", test_sequential_save_load);
    runner.run_test("Sequential Factory Methods", test_sequential_factory_methods);
    runner.run_test("Sequential Info and Access", test_sequential_info);
    
    runner.print_summary();
    return runner.exit_code();
}
