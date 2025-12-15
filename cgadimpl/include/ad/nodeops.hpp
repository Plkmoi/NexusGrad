// =====================
// file: cgadimpl/include/ag/detail/nodeops.hpp
// =====================
#pragma once

#include "ad/graph.hpp"
#include "ad/checkpoint.hpp"
#include "ad/kernels_api.hpp"
#include "ad/debug.hpp"

#include "ops/TensorOps.h"
#include "ops/UnaryOps/Arithmetics.h"
#include "ops/UnaryOps/Exponents.h"
#include "ops/UnaryOps/Reduction.h"
#include "ops/UnaryOps/Trigonometry.h"
#include "ops/Kernels.h"

#include <iostream>
#include <math.h>
#include <iterator>
#include <memory>

namespace ag {
namespace detail {

    // --- Node-Level Operations (Internal API) ---
    // These functions perform the core graph manipulation and tensor computations.

//std::shared_ptr<Node> checkpoint_nodeops(const std::shared_ptr<Node> &v, const CheckpointOptions &opts);

std::shared_ptr<Node> add_nodeops(const std::shared_ptr<Node>& a, const std::shared_ptr<Node>& b);
std::shared_ptr<Node> sub_nodeops(const std::shared_ptr<Node>& a, const std::shared_ptr<Node>& b);
std::shared_ptr<Node> mul_nodeops(const std::shared_ptr<Node>& a, const std::shared_ptr<Node>& b);
std::shared_ptr<Node> div_nodeops(const std::shared_ptr<Node>& a, const std::shared_ptr<Node>& b);

std::shared_ptr<Node> matmul_nodeops(const std::shared_ptr<Node>& a, const std::shared_ptr<Node>& b);
std::shared_ptr<Node> sum_nodeops(const std::shared_ptr<Node>& x);
std::shared_ptr<Node> flomul_nodeops(const std::shared_ptr<Node>& a, float b);
std::shared_ptr<Node> floadd_nodeops(float b, const std::shared_ptr<Node>& a);
std::shared_ptr<Node> flodiv_nodeops(float b, const std::shared_ptr<Node>& a);

inline std::shared_ptr<Node> operator+(const std::shared_ptr<Node>& a, const std::shared_ptr<Node>& b){ return add_nodeops(a,b);}
inline std::shared_ptr<Node> operator-(const std::shared_ptr<Node>& a, const std::shared_ptr<Node>& b){ return sub_nodeops(a,b);}
inline std::shared_ptr<Node> operator*(const std::shared_ptr<Node>& a, const std::shared_ptr<Node>& b){ return mul_nodeops(a,b);}
inline std::shared_ptr<Node> operator/(const std::shared_ptr<Node>& a, const std::shared_ptr<Node>& b){ return div_nodeops(a,b);}
inline std::shared_ptr<Node> operator*(const std::shared_ptr<Node>& a, float b){ return flomul_nodeops(a,b);}
inline std::shared_ptr<Node> operator*( float b, const std::shared_ptr<Node>& a){ return flomul_nodeops(a,b);}
inline std::shared_ptr<Node> operator/( float b, const std::shared_ptr<Node>& a){ return flodiv_nodeops(b,a);}
inline std::shared_ptr<Node> operator+( float b, const std::shared_ptr<Node>& a){ return floadd_nodeops(b,a);}
inline std::shared_ptr<Node> operator+( const std::shared_ptr<Node>& a, float b){ return floadd_nodeops(b,a);}

// unary elementwise
std::shared_ptr<Node> exp_nodeops(const std::shared_ptr<Node>& x);
std::shared_ptr<Node> log_nodeops(const std::shared_ptr<Node>& x);
std::shared_ptr<Node> tanh_nodeops(const std::shared_ptr<Node>& x);
std::shared_ptr<Node> sign_nodeops(const std::shared_ptr<Node>& x);
std::shared_ptr<Node> relumask_nodeops(const std::shared_ptr<Node>& x);
std::shared_ptr<Node> cosh_nodeops(const std::shared_ptr<Node>& x);
std::shared_ptr<Node> sinh_nodeops(const std::shared_ptr<Node>& x);
std::shared_ptr<Node> cos_nodeops(const std::shared_ptr<Node>& x);
std::shared_ptr<Node> sin_nodeops(const std::shared_ptr<Node>& x);
std::shared_ptr<Node> sqrt_nodeops(const std::shared_ptr<Node>& x);
std::shared_ptr<Node> reci_nodeops(const std::shared_ptr<Node>& a);

std::shared_ptr<Node> transpose_nodeops(const std::shared_ptr<Node>& x);

// rowwise reductions / softmax family
std::shared_ptr<Node> rowsum_nodeops(const std::shared_ptr<Node>& x); // [B,C] -> [B,1]
std::shared_ptr<Node> rowmax_nodeops(const std::shared_ptr<Node>& x); // [B,C] -> [B,1]
std::shared_ptr<Node> mean_all_nodeops( const std::shared_ptr<Node>& x); // scalar

// composite loss (one-hot targets)

} // namespace detail
} // namespace ag