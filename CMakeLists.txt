cmake_minimum_required(VERSION 3.10)
project(neural_inference_framework VERSION 0.1.0)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 设置输出目录
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# 包含目录
include_directories(${CMAKE_SOURCE_DIR}/include)

# 选项
option(BUILD_TESTS "Build tests" ON)
option(BUILD_EXAMPLES "Build examples" ON)
option(BUILD_BENCHMARKS "Build benchmarks" ON)
option(INSTALL_EXAMPLES "Install examples" OFF)

# 收集所有源文件的变量
set(PARENT_SOURCES "")

# 添加子模块（它们会向PARENT_SOURCES添加源文件）
add_subdirectory(src/core)
add_subdirectory(src/layers)
add_subdirectory(src/utils)
add_subdirectory(src/model)

# 主库 - 使用收集到的所有源文件
add_library(neural_core ${PARENT_SOURCES})

# 添加子目录
if(BUILD_TESTS)
    add_subdirectory(tests)
endif()

if(BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# 安装目标
install(TARGETS neural_core
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)

install(DIRECTORY include/ DESTINATION include
    FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h"
)

# 添加编译定义
target_compile_definitions(neural_core PRIVATE NEURAL_DEBUG)
