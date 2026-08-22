cmake_minimum_required(VERSION 3.16)
project(MpkBenchmark CXX)

set(CMAKE_CXX_STANDARD 17)

# 【关键修改】强制开启 Release 模式和最高优化
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# 手动添加优化参数
# -O3: 最高等级优化
# -march=native: 针对本机 CPU 架构优化（开启 AVX/AVX2/AVX-512 等）
# -ffast-math: 允许浮点数激进优化（可选，通常对 SpMV 有益）
# add_compile_options(-O3 -march=native -ffast-math)
add_compile_options(-O3)

# 查找依赖库
find_package(Ginkgo REQUIRED)
find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)

# 将所有源文件加入编译列表
add_executable(bench 
    main.cpp
    DC_creation.cpp
    DC_partitioning.cpp
    DC_permutations.cpp
    DC_traversal.cpp
)

# 链接库
target_link_libraries(bench PRIVATE 
    Ginkgo::ginkgo 
    OpenMP::OpenMP_CXX 
    Threads::Threads
)