cmake_minimum_required(VERSION 3.16)
project(MpkBenchmark LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# -----------------------------------------------------------------------------
# 编译选项配置 (Release + O3)
# -----------------------------------------------------------------------------
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# 针对 C++ (Host) 的优化
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-O3>)
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-march=native>) # 可选：针对本机 CPU 优化

# 针对 CUDA (Device) 的优化
# -O3: 优化等级
# --use_fast_math: 允许使用快速数学指令 (对 SpMV 性能有益)
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-O3>)
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)

# -----------------------------------------------------------------------------
# 查找依赖库
# -----------------------------------------------------------------------------
find_package(Ginkgo REQUIRED)
find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED) # 必须：用于 cuBLAS, cuSPARSE

# -----------------------------------------------------------------------------
# 构建目标
# -----------------------------------------------------------------------------
add_executable(bench
    main.cu
    DC_creation.cpp
    DC_partitioning.cpp
    DC_permutations.cpp
)

# -----------------------------------------------------------------------------
# 链接库
# -----------------------------------------------------------------------------
target_link_libraries(bench PRIVATE 
    Ginkgo::ginkgo 
    OpenMP::OpenMP_CXX 
    Threads::Threads
    CUDA::cudart    # CUDA Runtime
    CUDA::cublas    # cuBLAS (向量运算)
    CUDA::cusparse  # cuSPARSE (矩阵运算)
)

# 设置 CUDA 架构 (可选)
# 如果不设置，CMake 会尝试自动检测或使用默认值。
# 您也可以在 cmake 命令行中指定: -DCMAKE_CUDA_ARCHITECTURES=80
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set_property(TARGET bench PROPERTY CUDA_ARCHITECTURES native)
endif()