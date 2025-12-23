# Layers模块的CMakeLists.txt
# 添加层实现源文件
set(LAYER_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/layer.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/linear.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/conv2d.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/activation.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/pooling.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/batchnorm.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/flatten.cpp
)

set(PARENT_SOURCES ${PARENT_SOURCES} ${LAYER_SOURCES} PARENT_SCOPE)
