#pragma once
#include <ginkgo/ginkgo.hpp>
#include <omp.h>
#include <vector>
#include <iostream>
#include "DC.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

namespace fastmpk {

const int Cache_Size = 9216;
const int ThreadPerBlocks = 1024;

// 补充宏定义，防止未定义错误
#ifndef VALUE_TYPE
#define VALUE_TYPE double
#endif

template <int ThreadPerRow>
__forceinline__ __device__ void ReduceSum(VALUE_TYPE &val, unsigned int mask) 
{
    #pragma unroll ThreadPerRow
    for (int offset = ThreadPerRow / 2; offset > 0; offset >>= 1) 
        val += __shfl_down_sync(mask, val, offset);
}

// Mask of the ThreadPerRow consecutive lanes handling one row. Rows are packed
// in whole warps (32 % ThreadPerRow == 0), so the group is aligned in-warp.
// __shfl_down_sync traps as an illegal instruction if a thread passes a mask
// that does not include itself, so the previous ballot-based mask (nonzero only
// for the first row of each block) must not be used.
template <int ThreadPerRow>
__forceinline__ __device__ unsigned int RowLaneMask()
{
    const unsigned int bits = 0xffffffffu >> (32 - ThreadPerRow);
    const unsigned int base = (threadIdx.x & 31) & ~(unsigned int)(ThreadPerRow - 1);
    return bits << base;
}


// -----------------------------------------------------------------------------
// SpMV_kernel_once (Newton Basis)
// -----------------------------------------------------------------------------
template <unsigned int ThreadPerRow, int RowPerBlock>
__global__ void SpMV_kernel_once(int m, int offset, const int *csrRowPtr, const int *csrColIdx, const VALUE_TYPE *csrVal, VALUE_TYPE *x, VALUE_TYPE* y, VALUE_TYPE coeff, VALUE_TYPE sigma, VALUE_TYPE *accum)
{
    const int st = blockIdx.x * RowPerBlock + offset;
    if (st >= m) return;
    const int ed = min(m, st + RowPerBlock);
    
	const int row_id = threadIdx.x / ThreadPerRow;
	const int lane_id = threadIdx.x & (ThreadPerRow-1);
	const unsigned int mask = RowLaneMask<ThreadPerRow>();

    const int row = st + row_id;
    if (row < ed)
    {
        VALUE_TYPE sum = 0;
        for (int i = csrRowPtr[row] + lane_id; i < csrRowPtr[row+1]; i += ThreadPerRow)
            sum += x[csrColIdx[i]] * csrVal[i];
        ReduceSum<ThreadPerRow>(sum, mask);
        if (lane_id == 0) 
        {
            sum -= sigma * x[row];
            y[row] = sum;
            accum[row] += coeff * sum; 
        }
    }
}



// -----------------------------------------------------------------------------
// SpMV_kernel_twice (Newton Basis)
// -----------------------------------------------------------------------------
template <unsigned int ThreadPerRow, int RowPerBlock>
__global__ void SpMV_kernel_twice(const int *csrRowPtr, const int *csrColIdx, const VALUE_TYPE *csrVal, VALUE_TYPE *x, VALUE_TYPE* y, const int *row_offsets, VALUE_TYPE coeff1, VALUE_TYPE sigma1, VALUE_TYPE coeff2, VALUE_TYPE sigma2, VALUE_TYPE *accum)
{
    const int st = row_offsets[blockIdx.x], ed = row_offsets[blockIdx.x+1];
    if (st >= ed) return;

	const int row_id = threadIdx.x / ThreadPerRow;
	const int lane_id = threadIdx.x & (ThreadPerRow-1);
	unsigned int mask = RowLaneMask<ThreadPerRow>();
    
    for(int row = st + row_id; row < ed; row += RowPerBlock)
    {
        VALUE_TYPE sum = 0;
        for (int i = csrRowPtr[row] + lane_id; i < csrRowPtr[row+1]; i += ThreadPerRow)
            sum += x[csrColIdx[i]] * csrVal[i];
        ReduceSum<ThreadPerRow>(sum, mask);
        if (lane_id == 0)
        {
            sum -= sigma1 * x[row];
            y[row] = sum;
            accum[row] += coeff1 * sum; 
        }
    }
    
    __syncthreads();

    for(int row = st + row_id; row < ed; row += RowPerBlock)
    {
        VALUE_TYPE sum = 0;
        for (int i = csrRowPtr[row] + lane_id; i < csrRowPtr[row+1]; i += ThreadPerRow)
            sum += y[csrColIdx[i]] * csrVal[i];
        ReduceSum<ThreadPerRow>(sum, mask);
        if (lane_id == 0)
        {
            sum -= sigma2 * y[row];
            x[row] = sum;
            accum[row] += coeff2 * sum; 
        }
    }
}


template <int ThreadPerRow1, int ThreadPerRow2, int ThreadPerRow3>
void FastMPK_Kernel(int m, int K, int num_levels, const int *d_csrRowPtr, const int *d_csrColIdx, const VALUE_TYPE *d_csrVal, VALUE_TYPE *d_x, VALUE_TYPE* d_y, int *const *d_row_offsets, int *const *row_offsets, const int *blocks, const VALUE_TYPE *coeffs, const VALUE_TYPE *shifts, VALUE_TYPE *accum)
{
    if (num_levels > 2)
    {
        int num_blocks1 = (row_offsets[1][0] + (64 / ThreadPerRow1) - 1) / (64 / ThreadPerRow1);
        int num_blocks2 = (row_offsets[2][0] - row_offsets[1][0] + (64 / ThreadPerRow2) - 1) / (64 / ThreadPerRow2);
        int num_blocks3 = (m - row_offsets[2][0] + (64 / ThreadPerRow3) - 1) / (64 / ThreadPerRow3);
        int num_blocks_same = 0;

        if (ThreadPerRow2 == ThreadPerRow3)
            num_blocks_same = (m - row_offsets[1][0] + (64 / ThreadPerRow3) - 1) / (64 / ThreadPerRow3);

        if (ThreadPerRow2 != ThreadPerRow3)
        {

            SpMV_kernel_once <ThreadPerRow2, 64 / ThreadPerRow2> <<<num_blocks2, 64>>> (m, row_offsets[1][0], d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, coeffs[1], shifts[0], accum);
            SpMV_kernel_once <ThreadPerRow3, 64 / ThreadPerRow3> <<<num_blocks3, 64>>> (m, row_offsets[2][0], d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, coeffs[1], shifts[0], accum);
        }
        else
            SpMV_kernel_once <ThreadPerRow3, 64 / ThreadPerRow3> <<<num_blocks_same, 64>>> (m, row_offsets[1][0], d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, coeffs[1], shifts[0], accum);

        int k = 1;
        while(k <= K)
        {
            if (K == k)
            {
                SpMV_kernel_once <ThreadPerRow1, 64 / ThreadPerRow1> <<<num_blocks1, 64>>> (m, 0, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, coeffs[k], shifts[k-1], accum);
                return;
            }

            SpMV_kernel_twice <ThreadPerRow1, ThreadPerBlocks / ThreadPerRow1> <<<blocks[0], ThreadPerBlocks>>> (d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets[0], coeffs[k], shifts[k-1], coeffs[k+1], shifts[k], accum);

            k += 2;

            if (k > K)
            {
                if (ThreadPerRow2 != ThreadPerRow3)
                {
                    SpMV_kernel_once <ThreadPerRow2, 64 / ThreadPerRow2> <<<num_blocks2, 64>>> (m, row_offsets[1][0], d_csrRowPtr, d_csrColIdx, d_csrVal, d_y, d_x, coeffs[k-1], shifts[k-2], accum);
                    SpMV_kernel_once <ThreadPerRow3, 64 / ThreadPerRow3> <<<num_blocks3, 64>>> (m, row_offsets[2][0], d_csrRowPtr, d_csrColIdx, d_csrVal, d_y, d_x, coeffs[k-1], shifts[k-2], accum);
                }
                else
                    SpMV_kernel_once <ThreadPerRow3, 64 / ThreadPerRow3> <<<num_blocks_same, 64>>> (m, row_offsets[1][0], d_csrRowPtr, d_csrColIdx, d_csrVal, d_y, d_x, coeffs[k-1], shifts[k-2], accum);
            }
            else
            {
                SpMV_kernel_once <ThreadPerRow3, 64 / ThreadPerRow3> <<<num_blocks3, 64>>> (m, row_offsets[2][0], d_csrRowPtr, d_csrColIdx, d_csrVal, d_y, d_x, coeffs[k-1], shifts[k-2], accum);
                SpMV_kernel_twice <ThreadPerRow2, ThreadPerBlocks / ThreadPerRow2> <<<blocks[1], ThreadPerBlocks>>> (d_csrRowPtr, d_csrColIdx, d_csrVal, d_y, d_x, d_row_offsets[1], coeffs[k-1], shifts[k-2], coeffs[k], shifts[k-1], accum);
                SpMV_kernel_once <ThreadPerRow3, 64 / ThreadPerRow3> <<<num_blocks3, 64>>> (m, row_offsets[2][0], d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, coeffs[k], shifts[k-1], accum);
            }
        }
    }
    else
    {
        int num_blocks1 = (row_offsets[1][0] + (64 / ThreadPerRow1) - 1) / (64 / ThreadPerRow1);
        int num_blocks2 = (m - row_offsets[1][0] + (64 / ThreadPerRow2) - 1) / (64 / ThreadPerRow2);

        SpMV_kernel_once <ThreadPerRow2, 64 / ThreadPerRow2> <<<num_blocks2, 64>>> (m, row_offsets[1][0], d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, coeffs[1], shifts[0], accum);

        int k = 1;
        while(k <= K)
        {
            if (K == 1)
            {
                SpMV_kernel_once <ThreadPerRow1, 64 / ThreadPerRow1> <<<num_blocks1, 64>>> (m, 0, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, coeffs[k], shifts[k-1], accum);
                return;
            }

            SpMV_kernel_twice <ThreadPerRow1, ThreadPerBlocks / ThreadPerRow1> <<<blocks[0], ThreadPerBlocks>>> (d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets[0], coeffs[k], shifts[k-1], coeffs[k+1], shifts[k], accum);

            k += 2;

            SpMV_kernel_once <ThreadPerRow2, 64 / ThreadPerRow2> <<<num_blocks2, 64>>> (m, row_offsets[1][0], d_csrRowPtr, d_csrColIdx, d_csrVal, d_y, d_x, coeffs[k-1], shifts[k-2], accum);
            if (k <= K)
                SpMV_kernel_once <ThreadPerRow2, 64 / ThreadPerRow2> <<<num_blocks2, 64>>> (m, row_offsets[1][0], d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, coeffs[k], shifts[k-1], accum);
        }
    }
}


template <int ThreadPerRow1, int ThreadPerRow2>
inline void FastMPK_Select_Kernel_s3(int m, const int nnz, int K, int num_levels, const int *d_csrRowPtr, const int *d_csrColIdx, const VALUE_TYPE *d_csrVal, VALUE_TYPE *d_x, VALUE_TYPE* d_y, int *const *d_row_offsets, int *const *row_offsets, const int *blocks, const int *csrRowPtr, const VALUE_TYPE *coeffs, const VALUE_TYPE *shifts, VALUE_TYPE *accum)
{
    int current_density = ceil(1.0 * (nnz - csrRowPtr[row_offsets[2][0]]) / (m - row_offsets[2][0]));

    if (current_density > 80)
        FastMPK_Kernel <ThreadPerRow1, ThreadPerRow2, 32> (m, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, coeffs, shifts, accum);
    else if  (current_density > 40)
        FastMPK_Kernel <ThreadPerRow1, ThreadPerRow2, 16> (m, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, coeffs, shifts, accum);
    else if  (current_density > 12)
        FastMPK_Kernel <ThreadPerRow1, ThreadPerRow2, 8> (m, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, coeffs, shifts, accum);
    else if  (current_density > 6)
        FastMPK_Kernel <ThreadPerRow1, ThreadPerRow2, 4> (m, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, coeffs, shifts, accum);
    else if  (current_density > 2)
        FastMPK_Kernel <ThreadPerRow1, ThreadPerRow2, 2> (m, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, coeffs, shifts, accum);
    else
        FastMPK_Kernel <ThreadPerRow1, ThreadPerRow2, 1> (m, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, coeffs, shifts, accum);
}


template <int ThreadPerRow1>
inline void FastMPK_Select_Kernel_s2(int m, const int nnz, int K, int num_levels, const int *d_csrRowPtr, const int *d_csrColIdx, const VALUE_TYPE *d_csrVal, VALUE_TYPE *d_x, VALUE_TYPE* d_y, int *const *d_row_offsets, int *const *row_offsets, const int *blocks, const int *csrRowPtr, const VALUE_TYPE *coeffs, const VALUE_TYPE *shifts, VALUE_TYPE *accum)
{
    int current_density;
    
    if (num_levels > 2)
    {
        current_density = ceil(1.0 * (csrRowPtr[row_offsets[2][0]] - csrRowPtr[row_offsets[1][0]]) / (row_offsets[2][0] - row_offsets[1][0]));
        if (current_density > 80)
            FastMPK_Select_Kernel_s3 <ThreadPerRow1, 32> (m, nnz, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, csrRowPtr, coeffs, shifts, accum);
        else if  (current_density > 40)
            FastMPK_Select_Kernel_s3 <ThreadPerRow1, 16> (m, nnz, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, csrRowPtr, coeffs, shifts, accum);
        else if  (current_density > 12)
            FastMPK_Select_Kernel_s3 <ThreadPerRow1, 8> (m, nnz, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, csrRowPtr, coeffs, shifts, accum);
        else if  (current_density > 6)
            FastMPK_Select_Kernel_s3 <ThreadPerRow1, 4> (m, nnz, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, csrRowPtr, coeffs, shifts, accum);
        else if  (current_density > 2)
            FastMPK_Select_Kernel_s3 <ThreadPerRow1, 2> (m, nnz, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, csrRowPtr, coeffs, shifts, accum);
        else
            FastMPK_Select_Kernel_s3 <ThreadPerRow1, 1> (m, nnz, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, csrRowPtr, coeffs, shifts, accum);
    }
    else
    {
        current_density = ceil(1.0 * (nnz - csrRowPtr[row_offsets[1][0]]) / (m - row_offsets[1][0]));
        if (current_density > 80)
            FastMPK_Kernel <ThreadPerRow1, 32, 1> (m, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, coeffs, shifts, accum);
        else if  (current_density > 40)
            FastMPK_Kernel <ThreadPerRow1, 16, 1> (m, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, coeffs, shifts, accum);
        else if  (current_density > 12)
            FastMPK_Kernel <ThreadPerRow1, 8, 1> (m, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, coeffs, shifts, accum);
        else if  (current_density > 6)
            FastMPK_Kernel <ThreadPerRow1, 4, 1> (m, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, coeffs, shifts, accum);
        else if  (current_density > 2)
            FastMPK_Kernel <ThreadPerRow1, 2, 1> (m, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, coeffs, shifts, accum);
        else
            FastMPK_Kernel <ThreadPerRow1, 1, 1> (m, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, coeffs, shifts, accum);
    } 
}



inline void FastMPK_Select_Kernel_s1(int m, const int nnz, int K, int num_levels, const int *d_csrRowPtr, const int *d_csrColIdx, const VALUE_TYPE *d_csrVal, VALUE_TYPE *d_x, VALUE_TYPE* d_y, int *const *d_row_offsets, int *const *row_offsets, const int *blocks, const int *csrRowPtr, const VALUE_TYPE *coeffs, const VALUE_TYPE *shifts, VALUE_TYPE *accum)
{
    int current_density;
    current_density = ceil(1.0 * csrRowPtr[row_offsets[1][0]] / row_offsets[1][0]);

    if (current_density > 80)
        FastMPK_Select_Kernel_s2 <32> (m, nnz, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, csrRowPtr, coeffs, shifts, accum);
    else if  (current_density > 40)
        FastMPK_Select_Kernel_s2 <16> (m, nnz, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, csrRowPtr, coeffs, shifts, accum);     
    else if  (current_density > 12)
        FastMPK_Select_Kernel_s2 <8> (m, nnz, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, csrRowPtr, coeffs, shifts, accum);
    else if  (current_density > 6)
        FastMPK_Select_Kernel_s2 <4> (m, nnz, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, csrRowPtr, coeffs, shifts, accum);
    else if  (current_density > 2)
        FastMPK_Select_Kernel_s2 <2> (m, nnz, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, csrRowPtr, coeffs, shifts, accum);
    else
        FastMPK_Select_Kernel_s2 <1> (m, nnz, K, num_levels, d_csrRowPtr, d_csrColIdx, d_csrVal, d_x, d_y, d_row_offsets, row_offsets, blocks, csrRowPtr, coeffs, shifts, accum);
        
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
    dc_tree_out = new DC(n, Cache_Size, 2);
    dc_tree_out->DC_creation(tmp_cols.data(), tmp_rows.data(), n);
    std::cout << "FastMPK Tree created successfully!\n" << std::flush;
    int* ptr_rev = dc_tree_out->DC_get_RowRev();
    int* ptr_perm = dc_tree_out->DC_get_RowPerm();
    row_rev.resize(n); row_perm.resize(n);
    #pragma omp parallel for
    for(int i = 0; i < n; i++) { row_rev[i] = ptr_rev[i]; row_perm[i] = ptr_perm[i]; }


    // cudaFuncSetAttribute(SpMV_kernel_once, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
    // cudaFuncSetAttribute(SpMV_kernel_twice, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
    cudaFuncSetCacheConfig(SpMV_kernel_twice<32, ThreadPerBlocks / 32>, cudaFuncCachePreferL1);
    cudaFuncSetCacheConfig(SpMV_kernel_twice<16, ThreadPerBlocks / 16>, cudaFuncCachePreferL1);
    cudaFuncSetCacheConfig(SpMV_kernel_twice<8, ThreadPerBlocks / 8>, cudaFuncCachePreferL1);
    cudaFuncSetCacheConfig(SpMV_kernel_twice<4, ThreadPerBlocks / 4>, cudaFuncCachePreferL1);
    cudaFuncSetCacheConfig(SpMV_kernel_twice<2, ThreadPerBlocks / 2>, cudaFuncCachePreferL1);
    
    std::cout << "Initialization successfully!\n" << std::flush;
}

} // namespace fastmpk

// Method 3: FastMPK wo level Preconditioner (GPU)
class FastMPKPrecond : public gko::EnableLinOp<FastMPKPrecond> {
public:
    explicit FastMPKPrecond(std::shared_ptr<const gko::Executor> exec)
        : gko::EnableLinOp<FastMPKPrecond>(exec), 
          d_vals_(nullptr), d_rows_(nullptr), d_cols_(nullptr), h_rows_(nullptr),
          degree_(0), tree_(nullptr), 
          buf_in_(exec), buf_out_(exec) 
    {
        cublasCreate(&cublas_handle_);
        auto cuda_exec = std::dynamic_pointer_cast<const gko::CudaExecutor>(exec);
        if (cuda_exec) {
            cublasSetStream(cublas_handle_, cuda_exec->get_stream());
        }
    }

    FastMPKPrecond(std::shared_ptr<const gko::Executor> exec,
              int size, int degree, 
              const std::vector<double>& coeffs,
              const std::vector<double>& shifts, 
              const double* d_vals, const int* d_rows, const int* d_cols,
              const int* h_rows, 
              DC* tree)
        : gko::EnableLinOp<FastMPKPrecond>(exec, gko::dim<2>(size, size)),
          degree_(degree), 
          d_vals_(d_vals), d_rows_(d_rows), d_cols_(d_cols), h_rows_(h_rows),
          tree_(tree),
          coeffs_(coeffs), 
          shifts_(shifts), 
          buf_in_(exec, size), 
          buf_out_(exec, size)
    {
        // 1. 初始化 cuBLAS
        cublasCreate(&cublas_handle_);
        auto cuda_exec = std::dynamic_pointer_cast<const gko::CudaExecutor>(exec);
        if (cuda_exec) {
            cublasSetStream(cublas_handle_, cuda_exec->get_stream());
        }

        // 2. 获取分层信息 (Host端)
        int *host_row_offsets_ptr[3]; 
        int host_blocks_arr[3];
        num_levels_ = tree_->DC_get_GPU_Groups(host_row_offsets_ptr, host_blocks_arr);

        // 3. 将 Blocks 信息保存到成员变量
        h_blocks_.assign(host_blocks_arr, host_blocks_arr + 3);

        // 4. 将 Row Offsets 拷贝到 GPU 并保存指针
        d_row_offsets_.resize(num_levels_);
        for(int i = 0; i < num_levels_; i++) {
            int count = h_blocks_[i] + 1; 
            int* d_ptr;
            cudaMalloc((void**)&d_ptr, count * sizeof(int));
            cudaMemcpy(d_ptr, host_row_offsets_ptr[i], count * sizeof(int), cudaMemcpyHostToDevice);
            d_row_offsets_[i] = d_ptr;
            
            h_row_offsets_config_.push_back(host_row_offsets_ptr[i]);
        }
    }

    ~FastMPKPrecond() { 
        cublasDestroy(cublas_handle_);
        if (tree_) { delete tree_; tree_ = nullptr; } 
        for(int* ptr : d_row_offsets_) {
            if(ptr) cudaFree(ptr);
        }
    }

protected:
    void apply_impl(const gko::LinOp* b, gko::LinOp* x) const override {
        if (!d_vals_) return;

        auto dense_b = gko::as<gko::matrix::Dense<>>(b);
        auto dense_x = gko::as<gko::matrix::Dense<>>(x);

        int num_rows = this->get_size()[0];
        const double* b_vals = dense_b->get_const_values(); 
        double* x_vals = dense_x->get_values();             

        // 【修改】直接从 CPU vector 读取 c0
        double c0 = coeffs_[0];

        // x = b (Copy)
        cudaMemcpy(x_vals, b_vals, num_rows * sizeof(double), cudaMemcpyDeviceToDevice);

        // x = c0 * x (Scale) - c0 是 host 变量，cublasDscal 默认支持
        cublasDscal(cublas_handle_, num_rows, &c0, x_vals, 1);

        // buf_in = b (Copy)
        cudaMemcpy(buf_in_.get_data(), b_vals, num_rows * sizeof(double), cudaMemcpyDeviceToDevice);


        fastmpk::FastMPK_Select_Kernel_s1(num_rows, h_rows_[num_rows], degree_, num_levels_, d_rows_, d_cols_, d_vals_, buf_in_.get_data(), buf_out_.get_data(), d_row_offsets_.data(), h_row_offsets_config_.data(), h_blocks_.data(), h_rows_, coeffs_.data(), shifts_.data(), x_vals);
    }

    void apply_impl(const gko::LinOp* alpha, const gko::LinOp* b, const gko::LinOp* beta, gko::LinOp* x) const override {
        apply_impl(b, x);
    }

private:
    int degree_;
    int num_levels_;
    std::vector<double> coeffs_;
    std::vector<double> shifts_; 
    const double* d_vals_; const int* d_rows_; const int* d_cols_;
    const int* h_rows_; // Host Row Ptr

    DC* tree_; 
    mutable gko::array<double> buf_in_;
    mutable gko::array<double> buf_out_;

    cublasHandle_t cublas_handle_;

    // Row Offsets Management
    std::vector<int*> d_row_offsets_; // Device pointers
    std::vector<int*> h_row_offsets_config_; // Host pointers (from DC)
    std::vector<int> h_blocks_;
};