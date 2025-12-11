#include "ui/application.hpp"
#include <iostream>

int main() {
    try {
        NeuralVision::Application app("NeuralVision Studio - UI测试", 1200, 800);
        
        std::cout << "正在初始化应用..." << std::endl;
        if (!app.initialize()) {
            std::cerr << "初始化失败" << std::endl;
            return 1;
        }
        
        std::cout << "应用运行中，按ESC或点击关闭按钮退出..." << std::endl;
        return app.run();
        
    } catch (const std::exception& e) {
        std::cerr << "错误: " << e.what() << std::endl;
        return 1;
    }
}
