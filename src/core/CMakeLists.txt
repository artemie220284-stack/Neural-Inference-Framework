# Core模块的CMakeLists.txt

# 添加核心源文件
set(CORE_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/tensor.cpp
)

# 将核心源文件添加到父目录的变量中
set(PARENT_SOURCES ${PARENT_SOURCES} ${CORE_SOURCES} PARENT_SCOPE)