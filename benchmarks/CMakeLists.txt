# Benchmarks CMakeLists.txt
# 这个文件被主CMakeLists.txt包含
set(BENCHMARK_SOURCES
        benchmark_tensor.cpp
        benchmark_conv2d.cpp
)

# 为每个基准测试创建单独的可执行文件
foreach(benchmark_source ${BENCHMARK_SOURCES})
    # 获取文件名不带后缀
    get_filename_component(benchmark_name ${benchmark_source} NAME_WE)

    # 创建可执行文件
    add_executable(${benchmark_name} ${benchmark_source})

    # 链接主库
    target_link_libraries(${benchmark_name} neural_core)

    # 设置输出目录
    set_target_properties(${benchmark_name}
            PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/benchmarks
    )

    # 在Release模式下添加优化标志
    if(CMAKE_BUILD_TYPE STREQUAL "Release")
        target_compile_options(${benchmark_name} PRIVATE -O3 -march=native)
        target_compile_definitions(${benchmark_name} PRIVATE NDEBUG)
    endif()

    # 添加包含目录
    target_include_directories(${benchmark_name} PRIVATE ${CMAKE_SOURCE_DIR}/include)

    # 为每个benchmark添加一个运行目标（可选）
    add_custom_target(run_${benchmark_name}
            COMMAND ${benchmark_name}
            DEPENDS ${benchmark_name}
            WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/benchmarks
            COMMENT "Running benchmark: ${benchmark_name}"
    )
endforeach()

# 添加一个运行所有benchmark的目标
add_custom_target(run_all_benchmarks
        COMMAND echo "Running all benchmarks..."
        DEPENDS run_benchmark_tensor run_benchmark_conv2d
        COMMENT "Running all benchmarks"
)

# 可选：添加Google Benchmark库支持（如果需要更复杂的基准测试）
# find_package(benchmark)
# if(benchmark_FOUND)
#     message(STATUS "Google Benchmark found")
#     target_link_libraries(benchmark_tensor benchmark::benchmark)
#     target_link_libraries(benchmark_conv2d benchmark::benchmark)
# endif()