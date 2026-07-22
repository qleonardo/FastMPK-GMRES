#pragma once
#include <ginkgo/ginkgo.hpp>
#include <vector>

// Method 1: Ginkgo Native Implementation (Newton Basis Version)
class GinkgoPrecond : public gko::EnableLinOp<GinkgoPrecond> {
public:
    explicit GinkgoPrecond(std::shared_ptr<const gko::Executor> exec)
        : gko::EnableLinOp<GinkgoPrecond>(exec), degree_(0)
    {}

    // 构造函数：增加 shifts 参数
    GinkgoPrecond(std::shared_ptr<const gko::Executor> exec,
                  std::shared_ptr<const gko::LinOp> system_matrix,
                  int degree, 
                  const std::vector<double>& coeffs,
                  const std::vector<double>& shifts) // 【新增】
        : gko::EnableLinOp<GinkgoPrecond>(exec, system_matrix->get_size()),
          matrix_(system_matrix), degree_(degree), coeffs_(coeffs), shifts_(shifts)
    {}

protected:
    void apply_impl(const gko::LinOp* b, gko::LinOp* x) const override {
        // 保护：如果是空对象直接返回
        if (degree_ == 0) return;

        auto dense_b = gko::as<gko::matrix::Dense<>>(b);
        auto dense_x = gko::as<gko::matrix::Dense<>>(x);
        
        // 1. 初始化 x = c0 * b
        // v_in = b (作为 P0)
        dense_x->copy_from(dense_b);
        auto c0 = gko::initialize<gko::matrix::Dense<>>({coeffs_[0]}, this->get_executor());
        dense_x->scale(c0.get());

        auto v_in = dense_b->clone();
        auto v_out = dense_b->clone();

        // 2. 循环计算牛顿基底 (每次迭代处理 k 和 k+1 两项)
        // P_k = (A - sigma_{k-1}) * P_{k-1}
        for (int k = 1; k+1 <= degree_; k+=2) {
            // -------------------------------------------------
            // Step k: v_out = (A - sigma_{k-1}) * v_in
            // -------------------------------------------------
            // SpMV: v_out = A * v_in
            matrix_->apply(v_in.get(), v_out.get());
            
            // Shift: v_out -= sigma_{k-1} * v_in
            double sigma1 = shifts_[k-1];
            if (std::abs(sigma1) > 1e-15) {
                auto s1 = gko::initialize<gko::matrix::Dense<>>({-sigma1}, this->get_executor());
                v_out->add_scaled(s1.get(), v_in.get());
            }
            
            // Accumulate: x += c_k * v_out
            auto ck = gko::initialize<gko::matrix::Dense<>>({coeffs_[k]}, this->get_executor());
            dense_x->add_scaled(ck.get(), v_out.get());
            
            // -------------------------------------------------
            // Step k+1: v_in = (A - sigma_{k}) * v_out
            // -------------------------------------------------
            // SpMV: v_in = A * v_out
            matrix_->apply(v_out.get(), v_in.get());

            // Shift: v_in -= sigma_{k} * v_out
            double sigma2 = shifts_[k];
            if (std::abs(sigma2) > 1e-15) {
                auto s2 = gko::initialize<gko::matrix::Dense<>>({-sigma2}, this->get_executor());
                v_in->add_scaled(s2.get(), v_out.get());
            }
            
            // Accumulate: x += c_{k+1} * v_in
            auto ck_plus_1 = gko::initialize<gko::matrix::Dense<>>({coeffs_[k+1]}, this->get_executor());
            dense_x->add_scaled(ck_plus_1.get(), v_in.get());
        }

        // 3. 处理剩余项 (如果是奇数 degree)
        if (degree_ & 1)
        {
            // Last Step: v_out = (A - sigma_{degree-1}) * v_in
            matrix_->apply(v_in.get(), v_out.get());
            
            double sigma_last = shifts_[degree_-1];
            if (std::abs(sigma_last) > 1e-15) {
                auto s_last = gko::initialize<gko::matrix::Dense<>>({-sigma_last}, this->get_executor());
                v_out->add_scaled(s_last.get(), v_in.get());
            }

            // Accumulate: x += c_{degree} * v_out
            auto ck = gko::initialize<gko::matrix::Dense<>>({coeffs_[degree_]}, this->get_executor());
            dense_x->add_scaled(ck.get(), v_out.get());
        }
    }

    void apply_impl(const gko::LinOp* alpha, const gko::LinOp* b, const gko::LinOp* beta, gko::LinOp* x) const override {
        apply_impl(b, x);
    }

private:
    std::shared_ptr<const gko::LinOp> matrix_;
    int degree_;
    std::vector<double> coeffs_;
    std::vector<double> shifts_; 
};