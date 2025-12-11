#include "ui/application.hpp"
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include <GLFW/glfw3.h>
#include <iostream>

namespace NeuralVision {

// Pimpl实现类
class ApplicationImpl {
public:
    ApplicationImpl(const std::string& title, int width, int height)
        : title(title), width(width), height(height), window(nullptr) {}
    
    ~ApplicationImpl() {
        cleanup();
    }
    
    bool initialize() {
        // 初始化GLFW
        if (!glfwInit()) {
            std::cerr << "Failed to initialize GLFW" << std::endl;
            return false;
        }
        
        // 配置GLFW
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 2);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        #ifdef __APPLE__
        glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
        #endif
        glfwWindowHint(GLFW_COCOA_RETINA_FRAMEBUFFER, GLFW_TRUE);
        
        // 创建窗口
        window = glfwCreateWindow(width, height, title.c_str(), nullptr, nullptr);
        if (!window) {
            std::cerr << "Failed to create GLFW window" << std::endl;
            glfwTerminate();
            return false;
        }
        
        glfwMakeContextCurrent(window);
        glfwSwapInterval(1);  // 启用垂直同步
        
        // 初始化ImGui
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        
        // 设置ImGui后端
        ImGui_ImplGlfw_InitForOpenGL(window, true);
        ImGui_ImplOpenGL3_Init("#version 150");
        
        // 加载字体
        loadFonts();
        
        return true;
    }
    
    void loadFonts() {
        ImGuiIO& io = ImGui::GetIO();
        
        // 添加默认字体
        io.Fonts->AddFontDefault();
        
        // 可以添加更多字体...
        // io.Fonts->AddFontFromFileTTF("resources/fonts/SF-Pro.ttf", 16.0f);
    }
    
    int run() {
        if (!window) {
            std::cerr << "Window not initialized" << std::endl;
            return -1;
        }
        
        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();
            
            // 开始新帧
            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();
            
            // 渲染UI
            renderUI();
            
            // 结束渲染
            ImGui::Render();
            
            // OpenGL渲染
            int display_w, display_h;
            glfwGetFramebufferSize(window, &display_w, &display_h);
            glViewport(0, 0, display_w, display_h);
            glClearColor(clear_color.x, clear_color.y, clear_color.z, clear_color.w);
            glClear(GL_COLOR_BUFFER_BIT);
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
            
            glfwSwapBuffers(window);
        }
        
        return 0;
    }
    
    void renderUI() {
        // 主菜单栏
        if (ImGui::BeginMainMenuBar()) {
            if (ImGui::BeginMenu("NeuralVision")) {
                if (ImGui::MenuItem("关于")) {}
                if (ImGui::MenuItem("偏好设置")) {}
                ImGui::Separator();
                if (ImGui::MenuItem("退出", "Cmd+Q")) {
                    glfwSetWindowShouldClose(window, true);
                }
                ImGui::EndMenu();
            }
            ImGui::EndMainMenuBar();
        }
        
        // 主窗口
        ImGui::Begin("神经网络可视化工具", nullptr, ImGuiWindowFlags_NoCollapse);
        ImGui::Text("欢迎使用 NeuralVision Studio");
        ImGui::Text("这是一个独立的UI模块");
        ImGui::Text("窗口尺寸: %d x %d", width, height);
        
        if (ImGui::Button("测试按钮")) {
            std::cout << "按钮被点击!" << std::endl;
        }
        
        ImGui::ColorEdit3("背景色", (float*)&clear_color);
        ImGui::End();
    }
    
    void cleanup() {
        if (window) {
            ImGui_ImplOpenGL3_Shutdown();
            ImGui_ImplGlfw_Shutdown();
            ImGui::DestroyContext();
            glfwDestroyWindow(window);
            glfwTerminate();
            window = nullptr;
        }
    }
    
    void setTheme(Theme theme) {
        // 这里实现主题切换
        // 暂时使用默认主题
    }
    
    void setTitle(const std::string& newTitle) {
        title = newTitle;
        if (window) {
            glfwSetWindowTitle(window, title.c_str());
        }
    }
    
    void getWindowSize(int& w, int& h) const {
        w = width;
        h = height;
    }
    
    void setWindowSize(int w, int h) {
        width = w;
        height = h;
        if (window) {
            glfwSetWindowSize(window, w, h);
        }
    }

private:
    std::string title;
    int width;
    int height;
    GLFWwindow* window;
    ImVec4 clear_color = ImVec4(0.95f, 0.95f, 0.97f, 1.00f);  // macOS浅色背景
};

// Application类的实现
Application::Application(const std::string& title, int width, int height)
    : impl(std::make_unique<ApplicationImpl>(title, width, height)) {}

Application::~Application() = default;

Application::Application(Application&& other) noexcept = default;
Application& Application::operator=(Application&& other) noexcept = default;

void Application::setTheme(Theme theme) {
    impl->setTheme(theme);
}

bool Application::initialize() {
    return impl->initialize();
}

int Application::run() {
    return impl->run();
}

std::string Application::getTitle() const {
    return impl->title;
}

void Application::setTitle(const std::string& title) {
    impl->setTitle(title);
}

void Application::getWindowSize(int& width, int& height) const {
    impl->getWindowSize(width, height);
}

void Application::setWindowSize(int width, int height) {
    impl->setWindowSize(width, height);
}

} // namespace NeuralVision
