cmake_minimum_required(VERSION 3.15)
project(NeuralVisionUI)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找依赖
find_package(OpenGL REQUIRED)

# 包含目录
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/external/imgui
    ${CMAKE_SOURCE_DIR}/external/glfw/include
    ${CMAKE_SOURCE_DIR}/external/imgui/backends
)

# 如果是macOS，添加框架
if(APPLE)
    find_library(COCOA_LIB Cocoa)
    find_library(OPENGL_LIB OpenGL)
    find_library(IOKIT_LIB IOKit)
    find_library(COREVIDEO_LIB CoreVideo)
    set(EXTRA_LIBS ${COCOA_LIB} ${OPENGL_LIB} ${IOKIT_LIB} ${COREVIDEO_LIB})
endif()

# 创建UI库
add_library(neural_vision_ui STATIC
    src/application.cpp
    src/main_window.cpp
    src/macos_theme.cpp
    src/network_viewer.cpp
    src/inference_panel.cpp
)

# 链接库
target_link_libraries(neural_vision_ui PRIVATE
    imgui
    glfw
    ${EXTRA_LIBS}
)

# 创建可执行文件（可选，用于测试UI）
add_executable(ui_test src/test_main.cpp)
target_link_libraries(ui_test neural_vision_ui)
