cmake_minimum_required(VERSION 3.10)
project(neural_mnist VERSION 1.0)

set(CMAKE_CXX_STANDARD 17)

# 强制设置 OpenMP 编译标志
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fopenmp")

# 查找 OpenMP - 使用 REQUIRED
find_package(OpenMP REQUIRED)

if(OpenMP_FOUND)
    message(STATUS "Found OpenMP: ${OpenMP_CXX_FLAGS}")
    # 不要在这里定义 USE_OPENMP，让编译器处理
else()
    message(FATAL_ERROR "OpenMP not found")
endif()

# 查找 BLAS
# 查找 OpenBLAS（优先级高于通用 BLAS）
find_package(OpenBLAS)
if(OpenBLAS_FOUND)
    message(STATUS "Found OpenBLAS: ${OpenBLAS_LIBRARIES}")
    set(USE_OPENBLAS TRUE)
    set(BLAS_LIBRARIES ${OpenBLAS_LIBRARIES})
else()
    # 回退到通用 BLAS
    find_package(BLAS)
    if(BLAS_FOUND)
        message(STATUS "Found BLAS: ${BLAS_LIBRARIES}")
        set(USE_OPENBLAS TRUE)
        set(BLAS_LIBRARIES ${BLAS_LIBRARIES})
    else()
        message(WARNING "BLAS/OpenBLAS not found - matrix operations will be slow")
        set(BLAS_LIBRARIES "")
        set(USE_OPENBLAS FALSE)
    endif()
endif()

# 在函数中传递 USE_OPENBLAS 定义
function(add_neural_executable TARGET_NAME SOURCE_FILE)
    add_executable(${TARGET_NAME} ${SOURCE_FILE} ${CORE_SOURCES})

    # 添加编译定义
    target_compile_definitions(${TARGET_NAME} PRIVATE
            MNIST_DATA_DIR="${MNIST_DATA_DIR}"
    )

    # 如果有 OpenBLAS，添加定义
    if(USE_OPENBLAS)
        target_compile_definitions(${TARGET_NAME} PRIVATE USE_OPENBLAS)
        message(STATUS "Adding USE_OPENBLAS to ${TARGET_NAME}")
    endif()

    # 链接 OpenMP
    if(OpenMP_FOUND)
        target_link_libraries(${TARGET_NAME} PRIVATE OpenMP::OpenMP_CXX)
    endif()

    # 链接 BLAS/OpenBLAS
    if(BLAS_LIBRARIES)
        target_link_libraries(${TARGET_NAME} PRIVATE ${BLAS_LIBRARIES})
        message(STATUS "Linking ${TARGET_NAME} with BLAS: ${BLAS_LIBRARIES}")
    endif()

    # 链接数学库
    target_link_libraries(${TARGET_NAME} PRIVATE m)

    # 设置输出目录
    set_target_properties(${TARGET_NAME} PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
    )
endfunction()
# 包含目录
include_directories(include)

# 核心实现文件列表
set(CORE_SOURCES
        src/core/tensor.cpp
        src/layers/layer.cpp
        src/layers/linear.cpp
        src/layers/activation.cpp
        src/layers/conv2d.cpp
        src/layers/pooling.cpp
        src/layers/flatten.cpp
        src/layers/batchnorm.cpp
        src/utils/file_utils.cpp
        src/utils/mnist_loader.cpp
        src/model/sequential.cpp
        src/model/cnn.cpp
        src/backend/mnist_cnn_backend.cpp
)

# 设置数据目录
set(MNIST_DATA_DIR "${CMAKE_SOURCE_DIR}/data")
message(STATUS "MNIST data directory: ${MNIST_DATA_DIR}")

# 定义函数来添加可执行文件并设置优化
function(add_neural_executable TARGET_NAME SOURCE_FILE)
    add_executable(${TARGET_NAME} ${SOURCE_FILE} ${CORE_SOURCES})

    # 添加编译定义
    target_compile_definitions(${TARGET_NAME} PRIVATE
            MNIST_DATA_DIR="${MNIST_DATA_DIR}"
    )

    # 添加 USE_OPENBLAS 定义（如果是我们自己检测到的）
    if(BLAS_LIBRARIES)
        target_compile_definitions(${TARGET_NAME} PRIVATE USE_OPENBLAS)
    endif()

    # 链接 OpenMP - 这是关键
    if(OpenMP_FOUND)
        target_link_libraries(${TARGET_NAME} PRIVATE OpenMP::OpenMP_CXX)
    endif()

    # 链接 BLAS
    if(BLAS_LIBRARIES)
        target_link_libraries(${TARGET_NAME} PRIVATE ${BLAS_LIBRARIES})
    endif()

    # 链接数学库
    target_link_libraries(${TARGET_NAME} PRIVATE m)

    # 设置输出目录
    set_target_properties(${TARGET_NAME} PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
    )
endfunction()

# 添加各个可执行文件
add_neural_executable(train_mnist examples/mnist_training.cpp)
add_neural_executable(infer_mnist examples/cnn_inference.cpp)
add_neural_executable(simple_demo examples/simple_inference.cpp)

