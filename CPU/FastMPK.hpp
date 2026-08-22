#pragma once
#include <ginkgo/ginkgo.hpp>
#include <omp.h>
#include <vector>
#include <iostream>
#include "DC.h"

namespace fastmpk {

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
        // 纯 CSR SpMV
        for (int j = csrRowPtrA[i]; j < csrRowPtrA[i+1]; j++) 
            sum += x[csrColIdxA[j]] * csrValA[j];
        
        // 【新增】 Newton Shift: y = A*x - sigma*x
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


// -----------------------------------------------------------------------------
// Reordering Interface for FastMPK
// -----------------------------------------------------------------------------
inline void initialization(
    int n,
    const int* old_rows, const int* old_cols, const double* old_vals,
    std::vector<int>& row_rev, std::vector<int>& row_perm,
    DC*& dc_tree_out
) {
    // 1. 正确获取非零元数量 (从 old_rows[n] 获取)
    int nnz = old_rows[n]; 

    // 2. 准备临时数组 
    // 注意：DC_creation 可能会修改传入的数组，且我们需要非 const 指针。
    // row_ptr 的大小必须是 n + 1
    std::vector<int> tmp_rows(old_rows, old_rows + n + 1);
    std::vector<int> tmp_cols(old_cols, old_cols + nnz);

    cout << "FastMPK Tree begin to create!\n" << flush;
    
    // 创建 FastMPK 对象
    dc_tree_out = new DC(n, L2_Cache_Size * 0.9 / 12, 2, 6);
    
    // 传入 vector 的底层指针 (.data())
    dc_tree_out->DC_creation(tmp_cols.data(), tmp_rows.data(), n);
    
    cout << "FastMPK Tree created successfully!\n" << flush;

    // 3. 【关键修改】从 int* 转换到 std::vector
    // DC 类内部维护了指针，我们这里执行深拷贝
    int* ptr_rev = dc_tree_out->DC_get_RowRev();
    int* ptr_perm = dc_tree_out->DC_get_RowPerm();

    // 调整 vector 大小
    row_rev.resize(n);
    row_perm.resize(n);

    // 并行拷贝数据
    #pragma omp parallel for
    for(int i = 0; i < n; i++) {
        row_rev[i] = ptr_rev[i];
        row_perm[i] = ptr_perm[i];
    }

    cout << "Initialization successfully!\n" << flush;
}

} // namespace fastmpk

// Method 4: FastMPK Preconditioner
class FastMPKPrecond : public gko::EnableLinOp<FastMPKPrecond> {
public:
    // 默认构造函数
    explicit FastMPKPrecond(std::shared_ptr<const gko::Executor> exec)
        : gko::EnableLinOp<FastMPKPrecond>(exec),
          vals_(nullptr), rows_(nullptr), cols_(nullptr), degree_(0), tree_(nullptr)
    {}

    FastMPKPrecond(std::shared_ptr<const gko::Executor> exec,
              int size, int degree,
              const std::vector<double>& coeffs,
              const std::vector<double>& shifts,
              const double* vals, const int* rows, const int* cols,
              DC* tree)
        : gko::EnableLinOp<FastMPKPrecond>(exec, gko::dim<2>(size, size)),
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

    ~FastMPKPrecond() {
        if (tree_) {
            delete tree_;
            tree_ = nullptr;
        }
    }

protected:
    void apply_impl(const gko::LinOp* b, gko::LinOp* x) const override {
        if (!vals_) return;

        auto dense_b = gko::as<gko::matrix::Dense<>>(b);
        auto dense_x = gko::as<gko::matrix::Dense<>>(x);

        int num_rows = this->get_size()[0];
        const double* b_vals = dense_b->get_const_values();
        double* x_vals = dense_x->get_values();

        // 1. 初始化 Accumulator 和 Input Buffer
        double c0 = coeffs_[0];
        
        #pragma omp parallel for
        for (int i = 0; i < num_rows; ++i) {
            double val = b_vals[i]; 
            x_vals[i] = c0 * val;   // Init Accumulator (y = c0 * b)
            buf_in_[i] = val;       // Init Input Buffer (temp_in = b)
        }

        userArgsA_[5] = (char*)x_vals;
        userArgsB_[5] = (char*)x_vals;

        // 3. 调用 MPK Kernel
        // userArgs_ 已经包含了预设好的 A 和 B 指针
        tree_->DC_traversal_level(fastmpk::SpMV_kernel_once, fastmpk::SpMV_kernel_twice, userArgs_, degree_);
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