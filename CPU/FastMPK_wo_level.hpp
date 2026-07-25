#pragma once
#include <ginkgo/ginkgo.hpp>
#include <omp.h>
#include <vector>
#include <iostream>
#include "DC.h"

namespace fastmpk_wl {

const int L2_Cache_Size = 1024 * 1024;

// -----------------------------------------------------------------------------
// SpMV_kernel_once (Newton Basis)
// -----------------------------------------------------------------------------
inline void SpMV_kernel_once(char ** userArgs, DCArgs *treeArgs, int k)
{
    int *csrRowPtrA         = (int *)userArgs[0];
    int *csrColIdxA         = (int *)userArgs[1];
    VALUE_TYPE *csrValA     = (VALUE_TYPE *)userArgs[2];
    VALUE_TYPE *x           = (VALUE_TYPE *)userArgs[3];
    VALUE_TYPE *y           = (VALUE_TYPE *)userArgs[4];
    VALUE_TYPE *accum       = (VALUE_TYPE *)userArgs[5];
    VALUE_TYPE *coeffs      = (VALUE_TYPE *)userArgs[6];
    VALUE_TYPE *shifts      = (VALUE_TYPE *)userArgs[7]; 
   
    // Newton Basis: y = (A - sigma*I) * x
    // coeffs[k+1] 对应 ck
    VALUE_TYPE coeff = coeffs[k];
    VALUE_TYPE sigma = shifts[k-1];

    int ns = treeArgs->firstRow;
    int ne = treeArgs->lastRow;
    
    for (int i = ns; i < ne; i++)
    {
        VALUE_TYPE sum = 0;
        // CSR SpMV
        for (int j = csrRowPtrA[i]; j < csrRowPtrA[i+1]; j++) 
            sum += x[csrColIdxA[j]] * csrValA[j];
        
        // Newton Shift: y = A*x - sigma*x
        sum -= sigma * x[i];

        y[i] = sum;
        accum[i] += coeff * sum;
    }
}

// -----------------------------------------------------------------------------
// SpMV_kernel_twice (Newton Basis)
// -----------------------------------------------------------------------------
inline void SpMV_kernel_twice(char ** userArgs, DCArgs *treeArgs, int k)
{
    int *csrRowPtrA         = (int *)userArgs[0];
    int *csrColIdxA         = (int *)userArgs[1];
    VALUE_TYPE *csrValA     = (VALUE_TYPE *)userArgs[2];
    VALUE_TYPE *x           = (VALUE_TYPE *)userArgs[3];
    VALUE_TYPE *y           = (VALUE_TYPE *)userArgs[4];
    VALUE_TYPE *accum       = (VALUE_TYPE *)userArgs[5];
    VALUE_TYPE *coeffs      = (VALUE_TYPE *)userArgs[6];
    VALUE_TYPE *shifts      = (VALUE_TYPE *)userArgs[7];
   
    VALUE_TYPE coeff1 = coeffs[k];
    VALUE_TYPE coeff2 = coeffs[k+1];
    VALUE_TYPE sigma1 = shifts[k-1];
    VALUE_TYPE sigma2 = shifts[k];

    int ns = treeArgs->firstRow;
    int ne = treeArgs->lastRow;

    // Step 1: y = (A - sigma1) * x
    for (int i = ns; i < ne; i++)
    {
        VALUE_TYPE sum = 0;
        for (int j = csrRowPtrA[i]; j < csrRowPtrA[i+1]; j++) 
            sum += x[csrColIdxA[j]] * csrValA[j];
        
        sum -= sigma1 * x[i]; // Shift

        y[i] = sum;
        accum[i] += coeff1 * sum;
    }

    // Step 2: x = (A - sigma2) * y
    for (int i = ns; i < ne; i++)
    {
        VALUE_TYPE sum = 0;
        // #pragma omp simd
        for (int j = csrRowPtrA[i]; j < csrRowPtrA[i+1]; j++) 
            sum += y[csrColIdxA[j]] * csrValA[j];
        
        sum -= sigma2 * y[i]; // Shift

        x[i] = sum;
        accum[i] += coeff2 * sum;
    }
}

// Initialization (保持不变)
inline void initialization(
    int n, const int* old_rows, const int* old_cols, const double* old_vals,
    std::vector<int>& row_rev, std::vector<int>& row_perm, DC*& dc_tree_out) 
{
    int nnz = old_rows[n]; 
    std::vector<int> tmp_rows(old_rows, old_rows + n + 1);
    std::vector<int> tmp_cols(old_cols, old_cols + nnz);
    std::cout << "FastMPK Tree begin to create!\n" << std::flush;
    dc_tree_out = new DC(n, L2_Cache_Size * 0.9 / 12, 2);
    dc_tree_out->DC_creation(tmp_cols.data(), tmp_rows.data(), n);
    std::cout << "FastMPK Tree created successfully!\n" << std::flush;
    int* ptr_rev = dc_tree_out->DC_get_RowRev();
    int* ptr_perm = dc_tree_out->DC_get_RowPerm();
    row_rev.resize(n); row_perm.resize(n);
    #pragma omp parallel for
    for(int i = 0; i < n; i++) { row_rev[i] = ptr_rev[i]; row_perm[i] = ptr_perm[i]; }
    std::cout << "Initialization successfully!\n" << std::flush;
}

} // namespace fastmpk_wl

// Method 3: FastMPK wo level Preconditioner
class FastMPKWoLevelPrecond : public gko::EnableLinOp<FastMPKWoLevelPrecond> {
public:
    explicit FastMPKWoLevelPrecond(std::shared_ptr<const gko::Executor> exec)
        : gko::EnableLinOp<FastMPKWoLevelPrecond>(exec), vals_(nullptr), degree_(0), tree_(nullptr) {}

    FastMPKWoLevelPrecond(std::shared_ptr<const gko::Executor> exec,
              int size, int degree, 
              const std::vector<double>& coeffs,
              const std::vector<double>& shifts, 
              const double* vals, const int* rows, const int* cols,
              DC* tree)
        : gko::EnableLinOp<FastMPKWoLevelPrecond>(exec, gko::dim<2>(size, size)),
          degree_(degree), coeffs_(coeffs), shifts_(shifts), 
          vals_(vals), rows_(rows), cols_(cols), tree_(tree)
    {
        buf_in_.resize(size);
        buf_out_.resize(size);

        // userArgsA: Input(buf_in_) -> Output(buf_out_)
        userArgsA_[0] = (char*)rows_;
        userArgsA_[1] = (char*)cols_;
        userArgsA_[2] = (char*)vals_;
        userArgsA_[3] = (char*)buf_in_.data(); 
        userArgsA_[4] = (char*)buf_out_.data(); 
        userArgsA_[5] = nullptr; 
        userArgsA_[6] = (char*)coeffs_.data();
        userArgsA_[7] = (char*)shifts_.data(); 

        // userArgsB: Input(buf_out_) -> Output(buf_in_)
        userArgsB_[0] = (char*)rows_;
        userArgsB_[1] = (char*)cols_;
        userArgsB_[2] = (char*)vals_;
        userArgsB_[3] = (char*)buf_out_.data(); 
        userArgsB_[4] = (char*)buf_in_.data(); 
        userArgsB_[5] = nullptr;
        userArgsB_[6] = (char*)coeffs_.data();
        userArgsB_[7] = (char*)shifts_.data(); 

        userArgs_[0] = userArgsA_;
        userArgs_[1] = userArgsB_;
    }

    ~FastMPKWoLevelPrecond() { if (tree_) { delete tree_; tree_ = nullptr; } }

protected:
    void apply_impl(const gko::LinOp* b, gko::LinOp* x) const override {
        if (!vals_) return;

        auto dense_b = gko::as<gko::matrix::Dense<>>(b);
        auto dense_x = gko::as<gko::matrix::Dense<>>(x);

        int num_rows = this->get_size()[0];
        const double* b_vals = dense_b->get_const_values();
        double* x_vals = dense_x->get_values();

        double c0 = coeffs_[0];
        
        #pragma omp parallel for
        for (int i = 0; i < num_rows; ++i) {
            double val = b_vals[i]; 
            x_vals[i] = c0 * val;   
            buf_in_[i] = val;       
        }

        userArgsA_[5] = (char*)x_vals;
        userArgsB_[5] = (char*)x_vals;

        tree_->DC_traversal(fastmpk_wl::SpMV_kernel_once, fastmpk_wl::SpMV_kernel_twice, userArgs_, degree_);
    }

    void apply_impl(const gko::LinOp* alpha, const gko::LinOp* b, const gko::LinOp* beta, gko::LinOp* x) const override {
        apply_impl(b, x);
    }

private:
    int degree_;
    std::vector<double> coeffs_;
    std::vector<double> shifts_; 
    const double* vals_; const int* rows_; const int* cols_;
    DC* tree_; 
    mutable std::vector<double> buf_in_;
    mutable std::vector<double> buf_out_;

    mutable char* userArgsA_[8]; 
    mutable char* userArgsB_[8]; 
    mutable char** userArgs_[2];
};