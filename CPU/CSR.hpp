#pragma once
#include <ginkgo/ginkgo.hpp>
#include <omp.h>
#include <vector>

namespace csr {

inline void mpk_kernel(
    int degree, int num_rows,
    const double* vals, const int* rows, const int* cols,
    const double* x, double* y,
    const std::vector<double>& coeffs,
    const std::vector<double>& shifts, // New
    std::vector<double>& temp_in, 
    std::vector<double>& temp_out ) 
{
    // y = c0 * x
    #pragma omp parallel for
    for (int i = 0; i < num_rows; ++i) y[i] = coeffs[0] * x[i];

    #pragma omp parallel for
    for (int i = 0; i < num_rows; ++i) temp_in[i] = x[i];

    for (int k = 1; k+1 <= degree; k+=2) {
        double sigma1 = shifts[k-1]; // loop k starts from 1, so index is k-1
        double ck1 = coeffs[k];

        double sigma2 = shifts[k];
        double ck2 = coeffs[k+1];

        // SpMV + Shift
        #pragma omp parallel for
        for (int i = 0; i < num_rows; ++i) {
            double sum = 0.0;
            for (int idx = rows[i]; idx < rows[i+1]; ++idx) {
                sum += vals[idx] * temp_in[cols[idx]];
            }
            sum -= sigma1 * temp_in[i]; // Shift
            temp_out[i] = sum;
            y[i] += ck1 * sum;
        }

        #pragma omp parallel for
        for (int i = 0; i < num_rows; ++i) {
            double sum = 0.0;
            for (int idx = rows[i]; idx < rows[i+1]; ++idx) {
                sum += vals[idx] * temp_out[cols[idx]];
            }
            sum -= sigma2 * temp_out[i]; // Shift
            temp_in[i] = sum;
            y[i] += ck2 * sum;
        }
    }

    if (degree & 1)
    {
        double sigma = shifts[degree-1];
        double ck = coeffs[degree];
        #pragma omp parallel for
        for (int i = 0; i < num_rows; ++i) {
            double sum = 0.0;
            for (int idx = rows[i]; idx < rows[i+1]; ++idx) {
                sum += vals[idx] * temp_in[cols[idx]];
            }
            sum -= sigma * temp_in[i]; // Shift
            temp_out[i] = sum;
            y[i] += ck * sum;
        }
    }
}

} // namespace csr

class CSRPrecond : public gko::EnableLinOp<CSRPrecond> {
public:
    explicit CSRPrecond(std::shared_ptr<const gko::Executor> exec)
        : gko::EnableLinOp<CSRPrecond>(exec), vals_(nullptr), degree_(0) {}

    CSRPrecond(std::shared_ptr<const gko::Executor> exec,
               int size, int degree, 
               const std::vector<double>& coeffs,
               const std::vector<double>& shifts, // New
               const double* vals, const int* rows, const int* cols)
        : gko::EnableLinOp<CSRPrecond>(exec, gko::dim<2>(size, size)),
          degree_(degree), coeffs_(coeffs), shifts_(shifts),
          vals_(vals), rows_(rows), cols_(cols)
    {
        buf_in_.resize(size);
        buf_out_.resize(size);
    }

protected:
    void apply_impl(const gko::LinOp* b, gko::LinOp* x) const override {
        if (!vals_) return;
        auto dense_b = gko::as<gko::matrix::Dense<>>(b);
        auto dense_x = gko::as<gko::matrix::Dense<>>(x);
        
        csr::mpk_kernel(
            degree_, this->get_size()[0], vals_, rows_, cols_,
            dense_b->get_const_values(), dense_x->get_values(), coeffs_, shifts_,
            buf_in_, buf_out_
        );
    }
    void apply_impl(const gko::LinOp* alpha, const gko::LinOp* b, const gko::LinOp* beta, gko::LinOp* x) const override { apply_impl(b, x); }

private:
    int degree_;
    std::vector<double> coeffs_;
    std::vector<double> shifts_; // New
    const double* vals_; const int* rows_; const int* cols_;
    mutable std::vector<double> buf_in_; mutable std::vector<double> buf_out_;
};