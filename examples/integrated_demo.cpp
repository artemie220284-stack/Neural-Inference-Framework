#include "ui/application.hpp"
#include <iostream>

// 这里可以包含你的神经网络框架头文件
// #include "core/tensor.hpp"
// #include "layers/conv2d.hpp"
// 等等...

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "NeuralVision Studio - 集成演示" << std::endl;
    std::cout << "神经网络框架 + UI界面" << std::endl;
    std::cout << "========================================" << std::endl;
    
    try {
        // 创建应用
        NeuralVision::Application app("NeuralVision Studio", 1400, 900);
        
        // 设置macOS浅色主题
        app.setTheme(NeuralVision::Application::Theme::macOSLight);
        
        std::cout << "正在初始化..." << std::endl;
        
        // 初始化应用
        if (!app.initialize()) {
            std::cerr << "初始化失败" << std::endl;
            return 1;
        }
        
        // 这里可以初始化你的神经网络模型
        // 例如：
        // auto model = load_mnist_model("models/mnist_cnn.model");
        
        std::cout << "初始化成功!" << std::endl;
        std::cout << "按ESC或点击关闭按钮退出..." << std::endl;
        std::cout << "========================================" << std::endl;
        
        // 运行主循环
        return app.run();
        
    } catch (const std::exception& e) {
        std::cerr << "程序错误: " << e.what() << std::endl;
        return 1;
    }
}
