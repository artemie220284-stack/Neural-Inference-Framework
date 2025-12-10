# Utils模块的CMakeLists.txt
# 添加工具源文件
set(UTILS_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/file_utils.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/mnist_loader.cpp
)

set(PARENT_SOURCES ${PARENT_SOURCES} ${UTILS_SOURCES} PARENT_SCOPE)