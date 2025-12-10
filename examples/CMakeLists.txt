# Examples CMakeLists.txt
# 这个文件被主CMakeLists.txt包含

# 示例程序
add_executable(simple_inference simple_inference.cpp)
target_link_libraries(simple_inference neural_core)

add_executable(mnist_inference mnist_inference.cpp)
target_link_libraries(mnist_inference neural_core)

# 设置示例程序的编译属性
set_target_properties(simple_inference mnist_inference
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/examples
)

# 安装示例程序（可选）
if(INSTALL_EXAMPLES)
    install(TARGETS simple_inference mnist_inference
        RUNTIME DESTINATION examples
    )
endif()
