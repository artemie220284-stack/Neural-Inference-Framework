# Tests CMakeLists.txt
# 这个文件被主CMakeLists.txt包含

# 设置测试可执行文件的链接库
set(TEST_LIBS neural_core)

# Tensor测试
add_executable(test_tensor test_tensor.cpp test_utils.hpp)
target_link_libraries(test_tensor ${TEST_LIBS})

# Linear层测试
add_executable(test_linear test_linear.cpp test_utils.hpp)
target_link_libraries(test_linear ${TEST_LIBS})

# Conv2D测试
add_executable(test_conv2d test_conv2d.cpp test_utils.hpp)
target_link_libraries(test_conv2d ${TEST_LIBS})

# Pooling层测试 (新增)
add_executable(test_pooling test_pooling.cpp test_utils.hpp)
target_link_libraries(test_pooling ${TEST_LIBS})

# Activation层测试 (新增)
add_executable(test_activation test_activation.cpp test_utils.hpp)
target_link_libraries(test_activation ${TEST_LIBS})

# 模型测试
add_executable(test_model test_model.cpp test_utils.hpp)
target_link_libraries(test_model ${TEST_LIBS})

# 集成测试 (新增)
add_executable(test_integration test_integration.cpp test_utils.hpp)
target_link_libraries(test_integration ${TEST_LIBS})

# 添加测试目标到ctest
if(BUILD_TESTING)
    add_test(NAME test_tensor COMMAND test_tensor)
    add_test(NAME test_linear COMMAND test_linear)
    add_test(NAME test_conv2d COMMAND test_conv2d)
    add_test(NAME test_pooling COMMAND test_pooling)
    add_test(NAME test_activation COMMAND test_activation)
    add_test(NAME test_model COMMAND test_model)
    add_test(NAME test_integration COMMAND test_integration)
endif()

