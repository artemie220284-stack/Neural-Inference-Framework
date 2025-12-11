#pragma once
#include <string>
#include <memory>

namespace NeuralVision {

class ApplicationImpl;  // 前向声明，Pimpl模式

class Application {
public:
    enum class Theme {
        macOSLight,
        macOSDark,
        Classic
    };

    Application(const std::string& title, int width = 1400, int height = 900);
    ~Application();

    // 禁止拷贝
    Application(const Application&) = delete;
    Application& operator=(const Application&) = delete;

    // 移动语义
    Application(Application&&) noexcept;
    Application& operator=(Application&&) noexcept;

    // 设置主题
    void setTheme(Theme theme);
    
    // 初始化应用
    bool initialize();
    
    // 运行主循环
    int run();
    
    // 获取/设置窗口标题
    std::string getTitle() const;
    void setTitle(const std::string& title);
    
    // 获取/设置窗口尺寸
    void getWindowSize(int& width, int& height) const;
    void setWindowSize(int width, int height);

private:
    std::unique_ptr<ApplicationImpl> impl;
};

} // namespace NeuralVision
