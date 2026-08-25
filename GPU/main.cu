#include <ginkgo/ginkgo.hpp>
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <random>

#include "common.hpp"
// Include the three methods
#include "Ginkgo.hpp"
// #include "CSR.hpp"
#include "FastMPK.hpp"
#include "DC.h"

// Benchmark Runner
TestResult run_benchmark(
    std::shared_ptr<gko::Executor> exec,
    std::shared_ptr<gko::LinOp> A,
    std::shared_ptr<gko::LinOp> b,
    std::shared_ptr<gko::LinOp> x_init,
    std::shared_ptr<gko::LinOp> precond,
    std::string name)
{
    auto solver_gen = gko::solver::Gmres<>::build()
        .with_krylov_dim(100u)
        .with_criteria(
            gko::stop::Iteration::build().with_max_iters(1000u).on(exec),
            gko::stop::ResidualNorm<>::build().with_reduction_factor(1e-6).on(exec)
        )
        .on(exec);
    
    auto solver = solver_gen->generate(A);
    solver->set_preconditioner(precond);
    
    // Logger for iterations
    auto logger = gko::share(gko::log::Convergence<>::create());
    solver->add_logger(logger);

    // x_sol 必须是 clone 出来的独立对象，否则会污染下一次测试的初始值
    auto x_sol = x_init->clone();
    
    exec->synchronize();
    auto start = std::chrono::high_resolution_clock::now();
    
    solver->apply(b, x_sol);
    
    exec->synchronize();
    auto end = std::chrono::high_resolution_clock::now();
    
    int iters = logger->get_num_iterations();
    
    return {name, iters, std::chrono::duration<double>(end-start).count()};
}

int main(int argc, char* argv[]) {
    if (argc < 2) { std::cerr << "Usage: ./bench <matrix.mtx>" << std::endl; return 1; }
    std::string filename = argv[1];

    // ------------------------------------------------------------------------
    // 【修改 1】切换到 CUDA Executor (GPU)
    // ------------------------------------------------------------------------
    if (gko::CudaExecutor::get_num_devices() == 0) {
        std::cerr << "Error: No CUDA devices found!" << std::endl;
        return 1;
    }
    // 创建 GPU 执行器，0 表示第一块显卡
    auto exec = gko::CudaExecutor::create(0, gko::OmpExecutor::create());
    std::cout << "Running on NVIDIA GPU using CUDA Executor." << std::endl;

    // 1. Read & Normalize
    // gko::read 会自动将数据从文件读取到 CPU，然后拷贝到 GPU (exec)
    std::ifstream mtx_file(filename);
    std::shared_ptr<gko::matrix::Csr<>> A_raw = gko::share(gko::read<gko::matrix::Csr<>>(mtx_file, exec));
    
    int n = A_raw->get_size()[0];
    int nnz = A_raw->get_num_stored_elements();

    int degree = 40;
    // 1.1 Power Iteration for Lambda Max
    // 使用随机初始向量，避免 Laplacian 类矩阵(行和为0)的全1向量落在零空间
    double lambda_max = 1.0;
    {
        auto v1 = gko::matrix::Dense<>::create(exec, gko::dim<2>(n, 1));
        auto v2 = gko::matrix::Dense<>::create(exec, gko::dim<2>(n, 1));
        // 在 CPU 上生成随机初始向量
        auto v1_cpu = gko::matrix::Dense<>::create(exec->get_master(), gko::dim<2>(n, 1));
        {
            std::default_random_engine gen(123);
            std::uniform_real_distribution<double> dist(-1.0, 1.0);
            double* val = v1_cpu->get_values();
            for(int i=0; i<n; ++i) val[i] = dist(gen);
        }
        v1->copy_from(v1_cpu);
        auto norm_vec = gko::matrix::Dense<>::create(exec, gko::dim<2>(1, 1));
        for(int i=0; i<degree; ++i) {
            A_raw->apply(v1, v2);
            v2->compute_norm2(norm_vec);
            auto norm_cpu = gko::matrix::Dense<>::create(exec->get_master(), gko::dim<2>(1, 1));
            norm_cpu->copy_from(norm_vec);
            lambda_max = norm_cpu->get_const_values()[0];
            if (lambda_max < 1e-30) break;
            auto inv = gko::initialize<gko::matrix::Dense<>>({1.0/lambda_max}, exec);
            v2->scale(inv); v1->copy_from(v2);
        }
    }
    std::cout << "Lambda Max (Est): " << lambda_max << std::endl;
    
    // 1.2 Scale
    double scale = 1.0 / lambda_max;
    auto scale_op = gko::initialize<gko::matrix::Dense<>>({scale}, exec);
    A_raw->scale(scale_op);

    // 1.3 Power Iteration for Lambda Min (via B = cI - A, c = post-scale lambda_max = 1.0)
    double lambda_min = 1e-3;
    {
        double c = 1.0;
        auto v1 = gko::matrix::Dense<>::create(exec, gko::dim<2>(n, 1));
        auto v2 = gko::matrix::Dense<>::create(exec, gko::dim<2>(n, 1));
        auto v1_cpu = gko::matrix::Dense<>::create(exec->get_master(), gko::dim<2>(n, 1));
        {
            std::default_random_engine gen(456);
            std::uniform_real_distribution<double> dist(-1.0, 1.0);
            double* val = v1_cpu->get_values();
            for(int i=0; i<n; ++i) val[i] = dist(gen);
        }
        v1->copy_from(v1_cpu);
        auto norm_vec = gko::matrix::Dense<>::create(exec, gko::dim<2>(1, 1));
        double mu_max = 0.0;
        for(int i=0; i<degree; ++i) {
            A_raw->apply(v1, v2);
            // v2 = c * v1 - A * v1 = (cI-A) v1  (需要先在 CPU 写一个 custom kernel 或在 GPU 上做)
            // 使用 Ginkgo 的进阶线性组合: v2 = -1.0 * v2 + c * v1
            auto neg_one = gko::initialize<gko::matrix::Dense<>>({-1.0}, exec);
            auto c_val = gko::initialize<gko::matrix::Dense<>>({c}, exec);
            v2->scale(neg_one);           // v2 = -A * v1
            v2->add_scaled(c_val, v1);    // v2 = c*v1 - A*v1 = (cI-A)v1
            v2->compute_norm2(norm_vec);
            auto norm_cpu = gko::matrix::Dense<>::create(exec->get_master(), gko::dim<2>(1, 1));
            norm_cpu->copy_from(norm_vec);
            mu_max = norm_cpu->get_const_values()[0];
            if (mu_max < 1e-30) break;
            auto inv = gko::initialize<gko::matrix::Dense<>>({1.0/mu_max}, exec);
            v2->scale(inv); v1->copy_from(v2);
        }
        lambda_min = c - mu_max;
        if (lambda_min < 1e-12) lambda_min = 1e-12;
        std::cout << "Lambda Min (Est): " << lambda_min << ", Lambda Max: " << lambda_max << std::endl;
    }
    
    // ------------------------------------------------------------------------
    // 【修改 2】右端项 b 生成逻辑 (Host -> Device)
    // ------------------------------------------------------------------------
    // 1. 生成随机解向量 x_exact (必须在 CPU Master 上操作内存)
    auto x_exact_cpu = gko::matrix::Dense<>::create(exec->get_master(), gko::dim<2>(n, 1));
    {
        std::default_random_engine gen(42);
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        double* val = x_exact_cpu->get_values();
        for(int i=0; i<n; ++i) val[i] = dist(gen);
    }
    // 2. 拷贝到 GPU
    auto x_exact = gko::share(gko::clone(exec, x_exact_cpu));

    // 3. 计算 b = A * x_exact (GPU 上运算)
    std::shared_ptr<gko::matrix::Dense<>> b = gko::share(gko::matrix::Dense<>::create(exec, gko::dim<2>(n, 1)));
    A_raw->apply(x_exact.get(), b.get());

    // 4. 初始猜测 x_init (GPU 上全 0)
    std::shared_ptr<gko::matrix::Dense<>> x_init = gko::share(gko::matrix::Dense<>::create(exec, gko::dim<2>(n, 1)));
    x_init->fill(0.0);
    // ------------------------------------------------------------------------

    // 1.3 Coeffs & Shifts (Newton Basis)
    std::vector<double> coeffs, shifts;
    generate_chebyshev_newton_basis(degree, lambda_min, 1.0, coeffs, shifts);

    std::vector<TestResult> results;

    // ------------------------------------------------------------------------
    // Method 1: Ginkgo (Native GPU Support)
    // ------------------------------------------------------------------------
    // GinkgoPrecond 使用 gko::initialize 和 apply/scale，这些会自动在 exec (GPU) 上运行
    {
        auto precond = std::make_shared<GinkgoPrecond>(exec, A_raw, degree, coeffs, shifts);
        results.push_back(run_benchmark(exec, A_raw, b, x_init, precond, "Ginkgo (GPU)"));
    }

    // ------------------------------------------------------------------------
    // Method 2: CSR (GPU Version)
    // ------------------------------------------------------------------------
    {
        // A_raw 已经在 GPU 上 (因为 exec 是 CudaExecutor)
        // get_const_values 返回的是 GPU 显存指针
        // const double* d_vals = A_raw->get_const_values();
        // const int* d_rows = A_raw->get_const_row_ptrs();
        // const int* d_cols = A_raw->get_const_col_idxs();
        // int nnz = A_raw->get_num_stored_elements();
        
        // auto precond = std::make_shared<CSRPrecondGPU>(
        //     exec, n, degree, coeffs, shifts, d_vals, d_rows, d_cols, nnz
        // );
        // results.push_back(run_benchmark(exec, A_raw, b, x_init, precond, "CSR (GPU)"));
    }

    
    {
        // 3.1 Reorder Data Preparation
        std::vector<int> new_rows, new_cols;
        std::vector<double> new_vals;
        std::vector<int> row_rev, row_perm;

        DC* dc_tree = nullptr;
        
        // 创建 A_raw 的 CPU 副本 (A_host)
        // 这一步会将 GPU 上的数据拷贝回 CPU，供后续的 initialization 和 reorder 使用
        auto exec_host = exec->get_master();
        auto A_host = gko::clone(exec_host, A_raw); 

        // 使用 A_host (CPU指针) 而不是 A_raw (GPU指针)
        fastmpk::initialization(n, A_host->get_const_row_ptrs(), A_host->get_const_col_idxs(), 
                               A_host->get_const_values(), row_rev, row_perm, dc_tree);

        // reorder_matrix 也是在 CPU 上运行的，同样需要使用 A_host
        reorder_matrix(n, new_rows, new_cols, new_vals, A_host->get_const_row_ptrs(),    
                            A_host->get_const_col_idxs(), A_host->get_const_values(), 
                            row_rev, row_perm);
        
        // 3.2 Create Permuted Ginkgo Matrix
        // [修正] 使用迭代器构造函数，将数据从 CPU (vector) 拷贝到 GPU (exec)
        gko::array<double> val_arr{exec, new_vals.begin(), new_vals.end()};
        gko::array<int> col_arr{exec, new_cols.begin(), new_cols.end()};
        gko::array<int> row_arr{exec, new_rows.begin(), new_rows.end()};
        
        // 注意：Csr::create 会移动(move)这些 array，所以上面创建临时对象是可以的
        std::shared_ptr<gko::matrix::Csr<>> A_tilde = gko::share(
            gko::matrix::Csr<>::create(exec, gko::dim<2>(n, n), std::move(val_arr), std::move(col_arr), std::move(row_arr))
        );
        
        // 3.3 Permute Vector b
        // a. 将 b 拷贝到 CPU -> 【修正】使用 gko::share 包装为 shared_ptr
        auto b_host = gko::share(gko::clone(exec_host, b));
        
        // b. 在 CPU 上创建 b_tilde_host -> 【修正】使用 gko::share 包装为 shared_ptr
        auto b_tilde_host = gko::share(gko::matrix::Dense<>::create(exec_host, gko::dim<2>(n, 1)));
        
        // c. 在 CPU 上执行重排序 (现在传入的是 shared_ptr，匹配函数签名)
        reorder_vector(n, b_tilde_host, b_host, row_rev);
        
        // d. 将结果拷贝回 GPU (创建 b_tilde)
        // 【修正】同样使用 gko::share 包装 gko::clone 的结果
        std::shared_ptr<gko::matrix::Dense<>> b_tilde = gko::share(gko::clone(exec, b_tilde_host));

        // 3.4 Create FastMPK Preconditioner
        auto precond = std::make_shared<FastMPKPrecond>(
            exec, 
            n, 
            degree, 
            coeffs, 
            shifts, 
            A_tilde->get_const_values(),    // [修正] 传入 A_tilde 的 GPU 显存指针 (d_vals)
            A_tilde->get_const_row_ptrs(),  // [修正] 传入 A_tilde 的 GPU 显存指针 (d_rows)
            A_tilde->get_const_col_idxs(),  // [修正] 传入 A_tilde 的 GPU 显存指针 (d_cols)
            new_rows.data(),                // [新增] 传入 CPU 端的行指针 (h_rows)，用于密度判断
            dc_tree
        );

        results.push_back(run_benchmark(exec, A_tilde, b_tilde, x_init, precond, "FastMPK"));
    }
    

    // ------------------------------------------------------------------------
    // Output Results
    // ------------------------------------------------------------------------
    std::cout << "\n=== Results ===" << std::endl;
    std::cout << std::left << std::setw(15) << "Method" << std::setw(10) << "Iter" << std::setw(15) << "Time(s)" << std::endl;
    
    std::ofstream csv("benchmark_results.csv", std::ios::app);
    csv.seekp(0, std::ios::end);
    if (csv.tellp() == 0) csv << "Matrix,Rows,NNZ,Method,Iterations,Time\n";

    for (const auto& res : results) {
        std::cout << std::left << std::setw(15) << res.method_name 
                  << std::setw(10) << res.iterations 
                  << std::setw(15) << res.time_seconds << std::endl;
        
        csv << filename << "," << n << "," << nnz << "," 
            << res.method_name << "," << res.iterations << "," << res.time_seconds << "\n";
    }
    csv.close();

    // End-to-end speedup of FastMPK over the Ginkgo baseline
    double t_ginkgo = -1, t_fastmpk = -1;
    for (const auto& res : results) {
        if (res.method_name == "Ginkgo (GPU)") t_ginkgo = res.time_seconds;
        if (res.method_name == "FastMPK") t_fastmpk = res.time_seconds;
    }
    if (t_ginkgo > 0 && t_fastmpk > 0)
        std::cout << "\nFastMPK end-to-end speedup over Ginkgo: "
                  << std::fixed << std::setprecision(2) << t_ginkgo / t_fastmpk << "x" << std::endl;

    return 0;
}