#include <ginkgo/ginkgo.hpp>
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <iomanip>

#include "common.hpp"
// Include the three methods
#include "Ginkgo.hpp"
#include "CSR.hpp"
#include "FastMPK_wo_level.hpp"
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
    cout << filename << endl << flush;
    auto exec = gko::OmpExecutor::create();

    // 1. Read & Normalize
    std::ifstream mtx_file(filename);
    
    // 这样 A_raw 既可以被 Method 1 持有，也可以被 main 函数读取指针传给 Method 2
    std::shared_ptr<gko::matrix::Csr<>> A_raw = gko::share(gko::read<gko::matrix::Csr<>>(mtx_file, exec));
    
    int n = A_raw->get_size()[0];
    int nnz = A_raw->get_num_stored_elements();
    int degree = 40;

    // 1.1 Power Iteration for Lambda Max
    // 注意: 初始向量必须随机, 不能用全1向量 —— Laplacian 类矩阵行和为0,
    // 全1向量落在零空间里, A*v1=0, power iteration 第一步就归零产生 nan。
    double lambda_max = 1.0;
    {
        auto v1 = gko::matrix::Dense<>::create(exec, gko::dim<2>(n, 1));
        auto v2 = gko::matrix::Dense<>::create(exec, gko::dim<2>(n, 1));
        {
            std::default_random_engine gen(123);
            std::uniform_real_distribution<double> dist(-1.0, 1.0);
            double* val = v1->get_values();
            for(int i=0; i<n; ++i) val[i] = dist(gen);
        }
        auto norm_vec = gko::matrix::Dense<>::create(exec, gko::dim<2>(1, 1));
        for(int i=0; i<degree; ++i) {
            A_raw->apply(v1, v2);
            v2->compute_norm2(norm_vec);
            lambda_max = norm_vec->get_const_values()[0];
            if (lambda_max < 1e-30) break;   // 防止除零
            auto inv = gko::initialize<gko::matrix::Dense<>>({1.0/lambda_max}, exec);
            v2->scale(inv); v1->copy_from(v2);
        }
    }

    // 1.2 Scale
    double scale = 1.0 / lambda_max;
    auto scale_op = gko::initialize<gko::matrix::Dense<>>({scale}, exec);
    A_raw->scale(scale_op);

    // 1.3 Power Iteration for Lambda Min (via B = cI - A, c = post-scale lambda_max = 1.0)
    // B 的最大特征值 mu_max = c - lambda_min  =>  lambda_min = c - mu_max
    // 同样用随机初始向量, 避免落入零空间。
    double lambda_min = 1e-3;
    {
        double c = 1.0;  // 缩放后 lambda_max ≈ 1
        auto v1 = gko::matrix::Dense<>::create(exec, gko::dim<2>(n, 1));
        auto v2 = gko::matrix::Dense<>::create(exec, gko::dim<2>(n, 1));
        {
            std::default_random_engine gen(456);
            std::uniform_real_distribution<double> dist(-1.0, 1.0);
            double* val = v1->get_values();
            for(int i=0; i<n; ++i) val[i] = dist(gen);
        }
        auto norm_vec = gko::matrix::Dense<>::create(exec, gko::dim<2>(1, 1));
        double mu_max = 0.0;
        for(int i=0; i<degree; ++i) {
            A_raw->apply(v1, v2);                 // v2 = A * v1
            double* v2v = v2->get_values();
            const double* v1v = v1->get_const_values();
            #pragma omp parallel for
            for(int k=0; k<n; ++k) v2v[k] = c * v1v[k] - v2v[k];  // v2 = (cI-A) v1
            v2->compute_norm2(norm_vec);
            mu_max = norm_vec->get_const_values()[0];
            if (mu_max < 1e-30) break;   // 防止除零
            auto inv = gko::initialize<gko::matrix::Dense<>>({1.0/mu_max}, exec);
            v2->scale(inv); v1->copy_from(v2);
        }
        lambda_min = c - mu_max;
        if (lambda_min < 1e-12) lambda_min = 1e-12;   // 安全 clamp
        std::cerr << "lambda_min est = " << lambda_min
                  << ", lambda_max = " << lambda_max << std::endl;
    }
    
    // ------------------------------------------------------------------------
    // 【修改】右端项 b 生成逻辑：随机生成 x，计算 b = Ax
    // ------------------------------------------------------------------------
    // 1. 生成随机解向量 x_exact
    auto x_exact = gko::share(gko::matrix::Dense<>::create(exec, gko::dim<2>(n, 1)));
    {
        std::default_random_engine gen(42); // 固定种子以保证可复现性
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        double* val = x_exact->get_values();
        for(int i=0; i<n; ++i) val[i] = dist(gen);
    }

    // 2. 计算 b = A * x_exact
    std::shared_ptr<gko::matrix::Dense<>> b = gko::share(gko::matrix::Dense<>::create(exec, gko::dim<2>(n, 1)));
    A_raw->apply(x_exact.get(), b.get());

    // 3. 初始猜测 x_init 保持全 0
    std::shared_ptr<gko::matrix::Dense<>> x_init = gko::share(gko::matrix::Dense<>::create(exec, gko::dim<2>(n, 1)));
    x_init->fill(0.0);
    // ------------------------------------------------------------------------


    // 1.3 Coeffs & Shifts
    std::vector<double> coeffs, shifts;
    generate_chebyshev_newton_basis(degree, lambda_min, 1.0, coeffs, shifts);

    std::vector<TestResult> results;

    // ------------------------------------------------------------------------
    // Method 1: Ginkgo
    // ------------------------------------------------------------------------
    {
        auto precond = std::make_shared<GinkgoPrecond>(exec, A_raw, degree, coeffs, shifts);
        results.push_back(run_benchmark(exec, A_raw, b, x_init, precond, "Ginkgo"));
    }

    // ------------------------------------------------------------------------
    // Method 2: CSR
    // ------------------------------------------------------------------------
    {
        const double* vals = A_raw->get_const_values();
        const int* rows = A_raw->get_const_row_ptrs();
        const int* cols = A_raw->get_const_col_idxs();
        
        auto precond = std::make_shared<CSRPrecond>(
            exec, n, degree, coeffs, shifts, vals, rows, cols
        );
        results.push_back(run_benchmark(exec, A_raw, b, x_init, precond, "CSR"));
    }

    // ------------------------------------------------------------------------
    // Method 3: FastMPK wo level
    // ------------------------------------------------------------------------
    {
        // 3.1 Reorder Data Preparation
        std::vector<int> new_rows, new_cols;
        std::vector<double> new_vals;
        std::vector<int> row_rev, row_perm;

        DC* dc_tree = nullptr;

        fastmpk_wl::initialization(n, A_raw->get_const_row_ptrs(), A_raw->get_const_col_idxs(),
                               A_raw->get_const_values(), row_rev, row_perm, dc_tree);

        // Rerorder
        reorder_matrix(n, new_rows, new_cols, new_vals, A_raw->get_const_row_ptrs(),    
                            A_raw->get_const_col_idxs(), A_raw->get_const_values(), 
                            row_rev, row_perm);
        
        // 3.2 Create Permuted Ginkgo Matrix
        auto val_arr = gko::array<double>::view(exec, new_vals.size(), new_vals.data());
        auto col_arr = gko::array<int>::view(exec, new_cols.size(), new_cols.data());
        auto row_arr = gko::array<int>::view(exec, new_rows.size(), new_rows.data());
        
        std::shared_ptr<gko::matrix::Csr<>> A_tilde = gko::share(
            gko::matrix::Csr<>::create(exec, gko::dim<2>(n, n), val_arr, col_arr, row_arr)
        );
        
        // 3.3 Permute Vector b
        std::shared_ptr<gko::matrix::Dense<>> b_tilde = gko::share(
            gko::matrix::Dense<>::create(exec, gko::dim<2>(n, 1))
        );
        reorder_vector(n, b_tilde, b, row_rev);

        // 3.4 Create FastMPK wo level Preconditioner
        auto precond = std::make_shared<FastMPKWoLevelPrecond>(
            exec, n, degree, coeffs, shifts, 
            new_vals.data(), new_rows.data(), new_cols.data(), dc_tree
        );

        results.push_back(run_benchmark(exec, A_tilde, b_tilde, x_init, precond, "FastMPK_wo_level"));
    }

    // ------------------------------------------------------------------------
    // Method 4: FastMPK
    // ------------------------------------------------------------------------
    {
        // 4.1 Reorder Data Preparation
        std::vector<int> new_rows, new_cols;
        std::vector<double> new_vals;
        std::vector<int> row_rev, row_perm;

        DC* dc_tree = nullptr;

        fastmpk::initialization(n, A_raw->get_const_row_ptrs(), A_raw->get_const_col_idxs(),
                               A_raw->get_const_values(), row_rev, row_perm, dc_tree);

        // Rerorder
        reorder_matrix(n, new_rows, new_cols, new_vals, A_raw->get_const_row_ptrs(),    
                            A_raw->get_const_col_idxs(), A_raw->get_const_values(), 
                            row_rev, row_perm);
        
        // 3.2 Create Permuted Ginkgo Matrix
        auto val_arr = gko::array<double>::view(exec, new_vals.size(), new_vals.data());
        auto col_arr = gko::array<int>::view(exec, new_cols.size(), new_cols.data());
        auto row_arr = gko::array<int>::view(exec, new_rows.size(), new_rows.data());
        
        std::shared_ptr<gko::matrix::Csr<>> A_tilde = gko::share(
            gko::matrix::Csr<>::create(exec, gko::dim<2>(n, n), val_arr, col_arr, row_arr)
        );
        
        // 3.3 Permute Vector b
        std::shared_ptr<gko::matrix::Dense<>> b_tilde = gko::share(
            gko::matrix::Dense<>::create(exec, gko::dim<2>(n, 1))
        );
        reorder_vector(n, b_tilde, b, row_rev);

        // 4.4 Create FastMPK Preconditioner
        auto precond = std::make_shared<FastMPKPrecond>(
            exec, n, degree, coeffs, shifts, 
            new_vals.data(), new_rows.data(), new_cols.data(), dc_tree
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
        if (res.method_name == "Ginkgo") t_ginkgo = res.time_seconds;
        if (res.method_name == "FastMPK") t_fastmpk = res.time_seconds;
    }
    if (t_ginkgo > 0 && t_fastmpk > 0)
        std::cout << "\nFastMPK end-to-end speedup over Ginkgo: "
                  << std::fixed << std::setprecision(2) << t_ginkgo / t_fastmpk << "x" << std::endl;

    return 0;
}