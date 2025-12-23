# Model模块的CMakeLists.txt

# 添加模型源文件
set(MODEL_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/sequential.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cnn.cpp
)

# 添加模型头文件目录
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include/model
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include/core
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include/layers
)

# 创建模型库
add_library(model ${MODEL_SOURCES})

# 设置头文件目录
target_include_directories(model PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../../include/model
)

# 链接依赖库
target_link_libraries(model PUBLIC layers core)

# 将模型源文件添加到父目录的变量中
set(PARENT_SOURCES ${PARENT_SOURCES} ${MODEL_SOURCES} PARENT_SCOPE)
