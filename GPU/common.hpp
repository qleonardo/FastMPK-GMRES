#pragma once
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <ginkgo/ginkgo.hpp> 

using VALUE_TYPE = double;

struct TestResult {
    std::string method_name;
    int iterations;
    double time_seconds;
    double final_residual;
};

// -----------------------------------------------------------------------------
// 生成切比雪夫牛顿基底 (Newton Basis)
// 输出: coeffs (c_k), shifts (sigma_k)
// -----------------------------------------------------------------------------
inline void generate_chebyshev_newton_basis(int degree, double lambda_min, double lambda_max, 
                                            std::vector<double>& coeffs, std::vector<double>& shifts) 
{
    int n = degree + 1;
    coeffs.resize(n);
    shifts.resize(n, 0.0);

    // 1. 生成切比雪夫节点
    std::vector<double> nodes(n);
    double half_diff = 0.5 * (lambda_max - lambda_min);
    double half_sum  = 0.5 * (lambda_max + lambda_min);

    for (int i = 0; i < n; ++i) {
        double t = std::cos(M_PI * (2.0 * i + 1.0) / (2.0 * n));
        nodes[i] = half_diff * t + half_sum;
    }

    // 2. Leja 排序 (简单近似：位反转或间隔取点，保证数值稳定性)
    std::vector<double> leja_nodes = nodes;
    if (n > 1) {
        int j = 0;
        for (int i = 0; i < n; ++i) {
            leja_nodes[i] = nodes[j];
            j = (j + n/2 + (n&1)); 
            if (j >= n) j = (j % n) + 1;
            if (j >= n) j = 0; 
        }
    }

    // Shifts 即为排序后的节点 (Newton Basis: A - sigma_k I)
    for(int i=0; i<n; ++i) shifts[i] = leja_nodes[i];

    // 3. 计算牛顿形式的差商 (Divided Differences) for f(x) = 1/x
    for(int i=0; i<n; ++i) coeffs[i] = 1.0 / leja_nodes[i];

    for(int j=1; j<n; ++j) {
        for(int i=n-1; i>=j; --i) {
            coeffs[i] = (coeffs[i] - coeffs[i-1]) / (leja_nodes[i] - leja_nodes[i-j]);
        }
    }
}

// 保留原有的辅助函数 (重排等)
inline void reorder_matrix(int n, 
                           std::vector<int>& new_rows, 
                           std::vector<int>& new_cols, 
                           std::vector<double>& new_vals, 
                           const int* old_rows, const int* old_cols, const double* old_vals, 
                           const std::vector<int>& row_rev, const std::vector<int>& row_perm) 
{    
    new_rows.resize(n + 1);
    int nnz = old_rows[n];
    new_cols.resize(nnz);
    new_vals.resize(nnz);

    int* ptr_new_rows = new_rows.data();
    int* ptr_new_cols = new_cols.data();
    double* ptr_new_vals = new_vals.data();
    const int* perm = row_rev.data();  
    const int* inv_perm = row_perm.data(); 

    int j = 0;
    for (int i = 0; i < n; i++) {
        int old_row_idx = perm[i];
        ptr_new_rows[i] = j;
        j += old_rows[old_row_idx + 1] - old_rows[old_row_idx];
    }
    ptr_new_rows[n] = j;

    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        int old_row_idx = perm[i];
        int row_start = old_rows[old_row_idx];
        int row_len = old_rows[old_row_idx + 1] - row_start;
        
        std::vector<std::pair<int, double>> temp_pairs(row_len);
        for (int k = 0; k < row_len; k++) {
            temp_pairs[k] = {inv_perm[old_cols[row_start + k]], old_vals[row_start + k]};
        }
        std::sort(temp_pairs.begin(), temp_pairs.end());
        
        int dest_start = ptr_new_rows[i];
        for (int k = 0; k < row_len; k++) {
            ptr_new_cols[dest_start + k] = temp_pairs[k].first;
            ptr_new_vals[dest_start + k] = temp_pairs[k].second;
        }
    }
}

inline void reorder_vector(int n, std::shared_ptr<gko::matrix::Dense<>> b_tilde, 
                           std::shared_ptr<gko::matrix::Dense<>> b, const std::vector<int>& row_rev) 
{
    double* new_x_vals = b_tilde->get_values();
    const double* old_x_vals = b->get_const_values();
    const int* perm = row_rev.data();
    #pragma omp parallel for
    for(int i = 0; i < n; i++) new_x_vals[i] = old_x_vals[perm[i]];
}