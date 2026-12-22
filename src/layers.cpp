#include "neuralnet/layers.h"

#include "neuralnet/ops.h"
#include "neuralnet/random.h"
#include "neuralnet/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace nn {

namespace {

using RowVec = Eigen::Map<const Eigen::Matrix<float, 1, Eigen::Dynamic>>;

void require_same_size(const Tensor& a, const Tensor& b, const char* who) {
    if (a.size() != b.size())
        throw std::invalid_argument(std::string(who) + ": gradient " + shape_str(a.shape()) +
                                    " does not match " + shape_str(b.shape()));
}

void check_cached(const void* p, const char* who) {
    if (!p) throw std::logic_error(std::string(who) + ": backward() called before forward(training=true)");
}

}  // namespace

// ---------------------------------------------------------------------------- Dense

Dense::Dense(int64_t in_features, int64_t out_features, Regularization r) : reg(r) {
    if (in_features <= 0 || out_features <= 0) throw std::invalid_argument("dense: sizes must be positive");
    weight.resize({in_features, out_features});
    bias = Tensor({out_features}, 0.0f);
    const float limit = std::sqrt(6.0f / static_cast<float>(in_features + out_features));
    std::uniform_real_distribution<float> dist(-limit, limit);
    for (int64_t i = 0; i < weight.size(); ++i) weight[i] = dist(rng());
}

Dense::Dense(Tensor w, Tensor b, Regularization r) : weight(std::move(w)), bias(std::move(b)), reg(r) {
    if (weight.ndim() != 2) throw std::invalid_argument("dense: weight must be 2-D [in, out], got " + shape_str(weight.shape()));
    if (bias.size() != weight.dim(1))
        throw std::invalid_argument("dense: bias " + shape_str(bias.shape()) + " does not match weight " + shape_str(weight.shape()));
    bias.reshape({weight.dim(1)});
}

Shape Dense::output_shape(const Shape& input) const {
    if (input.size() < 2 || input.back() != in_features())
        throw std::invalid_argument("dense: expects " + std::to_string(in_features()) + " features in the last dimension, input is " +
                                    shape_str(input));
    Shape out = input;
    out.back() = out_features();
    return out;
}

void Dense::forward(const Tensor& x, Tensor& y, bool training) {
    const int64_t in = in_features(), out = out_features();
    if (x.ndim() < 2 || x.dim(-1) != in)
        throw std::invalid_argument("dense: expects " + std::to_string(in) + " features in the last dimension, got " + shape_str(x.shape()));
    const int64_t rows = x.size() / in;
    Shape ys = x.shape();
    ys.back() = out;
    y.resize(ys);
    ops::gemm(x.data(), weight.data(), y.data(), rows, out, in, false, false, false);
    RowVec b(bias.data(), out);
    MatMap ym(y.data(), rows, out);
    ThreadPool::global().parallel_for(rows, std::max<int64_t>(1, (1 << 15) / out), [&](int64_t r0, int64_t r1) {
        ym.middleRows(r0, r1 - r0).rowwise() += b;
    });
    x_ = training ? &x : nullptr;
}

void Dense::backward(const Tensor& dy, Tensor& dx) {
    check_cached(x_, "dense");
    const int64_t in = in_features(), out = out_features();
    const int64_t rows = x_->size() / in;
    if (dy.size() != rows * out) throw std::invalid_argument("dense: gradient has wrong shape");

    d_weight.resize({in, out});
    ops::gemm(x_->data(), dy.data(), d_weight.data(), in, out, rows, /*trans_a=*/true, false, false);
    d_bias.resize({out});
    Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic>>(d_bias.data(), out) = ConstMatMap(dy.data(), rows, out).colwise().sum();

    if (reg.weight_l1 > 0) d_weight.arr() += static_cast<float>(reg.weight_l1) * (weight.arr() >= 0).cast<float>().unaryExpr([](float v) { return v * 2.0f - 1.0f; });
    if (reg.weight_l2 > 0) d_weight.arr() += static_cast<float>(2.0 * reg.weight_l2) * weight.arr();
    if (reg.bias_l1 > 0) d_bias.arr() += static_cast<float>(reg.bias_l1) * (bias.arr() >= 0).cast<float>().unaryExpr([](float v) { return v * 2.0f - 1.0f; });
    if (reg.bias_l2 > 0) d_bias.arr() += static_cast<float>(2.0 * reg.bias_l2) * bias.arr();

    dx.resize(x_->shape());
    ops::gemm(dy.data(), weight.data(), dx.data(), rows, in, out, false, /*trans_b=*/true, false);
}

std::vector<Param> Dense::params() {
    if (d_weight.size() != weight.size()) d_weight = Tensor::zeros_like(weight);
    if (d_bias.size() != bias.size()) d_bias = Tensor::zeros_like(bias);
    return {{"weight", &weight, &d_weight}, {"bias", &bias, &d_bias}};
}

double Dense::regularization_loss() const {
    double loss = 0.0;
    if (reg.weight_l1 > 0) loss += reg.weight_l1 * weight.arr().abs().cast<double>().sum();
    if (reg.weight_l2 > 0) loss += reg.weight_l2 * weight.arr().square().cast<double>().sum();
    if (reg.bias_l1 > 0) loss += reg.bias_l1 * bias.arr().abs().cast<double>().sum();
    if (reg.bias_l2 > 0) loss += reg.bias_l2 * bias.arr().square().cast<double>().sum();
    return loss;
}

json::Value Dense::config() const {
    json::Value c = json::Value::object();
    c["in_features"] = in_features();
    c["out_features"] = out_features();
    if (reg.weight_l1 > 0) c["weight_l1"] = reg.weight_l1;
    if (reg.weight_l2 > 0) c["weight_l2"] = reg.weight_l2;
    if (reg.bias_l1 > 0) c["bias_l1"] = reg.bias_l1;
    if (reg.bias_l2 > 0) c["bias_l2"] = reg.bias_l2;
    return c;
}

// ---------------------------------------------------------------------------- Activations

void ReLU::forward(const Tensor& x, Tensor& y, bool training) {
    y.resize(x.shape());
    ops::parallel_elements(x.size(), [&](int64_t a, int64_t b) {
        y.arr().segment(a, b - a) = x.arr().segment(a, b - a).max(0.0f);
    });
    x_ = training ? &x : nullptr;
}

void ReLU::backward(const Tensor& dy, Tensor& dx) {
    check_cached(x_, "relu");
    require_same_size(dy, *x_, "relu");
    dx.resize(x_->shape());
    ops::parallel_elements(dy.size(), [&](int64_t a, int64_t b) {
        dx.arr().segment(a, b - a) = (x_->arr().segment(a, b - a) > 0.0f).select(dy.arr().segment(a, b - a), 0.0f);
    });
}

void LeakyReLU::forward(const Tensor& x, Tensor& y, bool training) {
    y.resize(x.shape());
    const float s = slope;
    ops::parallel_elements(x.size(), [&](int64_t a, int64_t b) {
        auto xs = x.arr().segment(a, b - a);
        y.arr().segment(a, b - a) = (xs > 0.0f).select(xs, xs * s);
    });
    x_ = training ? &x : nullptr;
}

void LeakyReLU::backward(const Tensor& dy, Tensor& dx) {
    check_cached(x_, "leaky_relu");
    require_same_size(dy, *x_, "leaky_relu");
    dx.resize(x_->shape());
    const float s = slope;
    ops::parallel_elements(dy.size(), [&](int64_t a, int64_t b) {
        auto g = dy.arr().segment(a, b - a);
        dx.arr().segment(a, b - a) = (x_->arr().segment(a, b - a) > 0.0f).select(g, g * s);
    });
}

json::Value LeakyReLU::config() const {
    json::Value c = json::Value::object();
    c["negative_slope"] = static_cast<double>(slope);
    return c;
}

void Sigmoid::forward(const Tensor& x, Tensor& y, bool training) {
    y.resize(x.shape());
    ops::parallel_elements(x.size(), [&](int64_t a, int64_t b) {
        y.arr().segment(a, b - a) = 1.0f / (1.0f + (-x.arr().segment(a, b - a)).exp());
    });
    if (training) y_ = y; else y_ = Tensor();
}

void Sigmoid::backward(const Tensor& dy, Tensor& dx) {
    check_cached(y_.empty() ? nullptr : &y_, "sigmoid");
    require_same_size(dy, y_, "sigmoid");
    dx.resize(y_.shape());
    dx.arr() = dy.arr() * y_.arr() * (1.0f - y_.arr());
}

void Tanh::forward(const Tensor& x, Tensor& y, bool training) {
    y.resize(x.shape());
    ops::parallel_elements(x.size(), [&](int64_t a, int64_t b) {
        y.arr().segment(a, b - a) = x.arr().segment(a, b - a).tanh();
    });
    if (training) y_ = y; else y_ = Tensor();
}

void Tanh::backward(const Tensor& dy, Tensor& dx) {
    check_cached(y_.empty() ? nullptr : &y_, "tanh");
    require_same_size(dy, y_, "tanh");
    dx.resize(y_.shape());
    dx.arr() = dy.arr() * (1.0f - y_.arr().square());
}

void Linear::forward(const Tensor& x, Tensor& y, bool) { y = x; }
void Linear::backward(const Tensor& dy, Tensor& dx) { dx = dy; }

void Softmax::forward(const Tensor& x, Tensor& y, bool training) {
    y.resize(x.shape());
    if (x.size() == 0) return;
    const int64_t cols = x.dim(-1), rows = x.size() / cols;
    ConstMatMap xm(x.data(), rows, cols);
    MatMap ym(y.data(), rows, cols);
    ThreadPool::global().parallel_for(rows, std::max<int64_t>(1, (1 << 14) / cols), [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            auto in = xm.row(r).array();
            auto out = ym.row(r).array();
            out = (in - in.maxCoeff()).exp();
            out /= out.sum();
        }
    });
    if (training) y_ = y; else y_ = Tensor();
}

void Softmax::backward(const Tensor& dy, Tensor& dx) {
    check_cached(y_.empty() ? nullptr : &y_, "softmax");
    require_same_size(dy, y_, "softmax");
    dx.resize(y_.shape());
    const int64_t cols = y_.dim(-1), rows = y_.size() / cols;
    ConstMatMap ym(y_.data(), rows, cols), gm(dy.data(), rows, cols);
    MatMap dm(dx.data(), rows, cols);
    // dx = y * (dy - sum(dy * y)) per row: the Jacobian product without building the matrix.
    for (int64_t r = 0; r < rows; ++r) {
        auto yr = ym.row(r).array();
        auto gr = gm.row(r).array();
        float dot = (yr * gr).sum();
        dm.row(r).array() = yr * (gr - dot);
    }
}

// ---------------------------------------------------------------------------- More activations

namespace {
struct ActName { Activation::Kind kind; const char* name; };
constexpr ActName kActNames[] = {
    {Activation::Kind::ReLU6, "relu6"},             {Activation::Kind::SiLU, "silu"},
    {Activation::Kind::GELU, "gelu"},               {Activation::Kind::GELUTanh, "gelu_tanh"},
    {Activation::Kind::Hardsigmoid, "hardsigmoid"}, {Activation::Kind::Hardswish, "hardswish"},
    {Activation::Kind::Exp, "exp"},
};
constexpr float kInvSqrt2 = 0.70710678118654752f;
constexpr float kSqrt2OverPi = 0.79788456080286536f;
constexpr float kInvSqrt2Pi = 0.39894228040143268f;

float act_f(Activation::Kind k, float x) {
    switch (k) {
        case Activation::Kind::ReLU6: return std::min(std::max(x, 0.0f), 6.0f);
        case Activation::Kind::SiLU: return x / (1.0f + std::exp(-x));
        case Activation::Kind::GELU: return 0.5f * x * (1.0f + std::erf(x * kInvSqrt2));
        case Activation::Kind::GELUTanh: return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
        case Activation::Kind::Hardsigmoid: return std::min(std::max(x + 3.0f, 0.0f), 6.0f) / 6.0f;
        case Activation::Kind::Hardswish: return x * std::min(std::max(x + 3.0f, 0.0f), 6.0f) / 6.0f;
        case Activation::Kind::Exp: return std::exp(x);
    }
    return x;
}

float act_df(Activation::Kind k, float x) {
    switch (k) {
        case Activation::Kind::ReLU6: return (x > 0.0f && x < 6.0f) ? 1.0f : 0.0f;
        case Activation::Kind::SiLU: { float s = 1.0f / (1.0f + std::exp(-x)); return s * (1.0f + x * (1.0f - s)); }
        case Activation::Kind::GELU: return 0.5f * (1.0f + std::erf(x * kInvSqrt2)) + x * kInvSqrt2Pi * std::exp(-0.5f * x * x);
        case Activation::Kind::GELUTanh: {
            float u = kSqrt2OverPi * (x + 0.044715f * x * x * x), t = std::tanh(u);
            return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * kSqrt2OverPi * (1.0f + 3.0f * 0.044715f * x * x);
        }
        case Activation::Kind::Hardsigmoid: return (x > -3.0f && x < 3.0f) ? 1.0f / 6.0f : 0.0f;
        case Activation::Kind::Hardswish: return x < -3.0f ? 0.0f : (x > 3.0f ? 1.0f : (2.0f * x + 3.0f) / 6.0f);
        case Activation::Kind::Exp: return std::exp(x);
    }
    return 1.0f;
}
}  // namespace

bool Activation::known(const std::string& type) {
    for (const ActName& a : kActNames) if (type == a.name) return true;
    return false;
}

Activation::Kind Activation::parse(const std::string& type) {
    for (const ActName& a : kActNames) if (type == a.name) return a.kind;
    throw std::invalid_argument("unknown activation \"" + type + "\"");
}

std::string Activation::type() const {
    for (const ActName& a : kActNames) if (a.kind == kind) return a.name;
    return "?";
}

void Activation::forward(const Tensor& x, Tensor& y, bool training) {
    y.resize(x.shape());
    const Kind k = kind;
    const float* in = x.data();
    float* out = y.data();
    ops::parallel_elements(x.size(), [&](int64_t a, int64_t b) {
        for (int64_t i = a; i < b; ++i) out[i] = act_f(k, in[i]);
    });
    x_ = training ? &x : nullptr;
}

void Activation::backward(const Tensor& dy, Tensor& dx) {
    const std::string t = type();
    check_cached(x_, t.c_str());
    require_same_size(dy, *x_, t.c_str());
    dx.resize(x_->shape());
    for (int64_t i = 0; i < dy.size(); ++i) dx[i] = dy[i] * act_df(kind, (*x_)[i]);
}

// ---------------------------------------------------------------------------- Dropout / Flatten

Dropout::Dropout(float drop_rate) : rate(drop_rate) {
    if (!(rate >= 0.0f && rate < 1.0f)) throw std::invalid_argument("dropout: rate must be in [0, 1)");
}

void Dropout::forward(const Tensor& x, Tensor& y, bool training) {
    trained_ = training;
    if (!training || rate == 0.0f) {
        y = x;
        return;
    }
    const float keep = 1.0f - rate;
    std::bernoulli_distribution keep_dist(keep);
    mask_.resize(x.shape());
    for (int64_t i = 0; i < mask_.size(); ++i) mask_[i] = keep_dist(rng()) ? 1.0f / keep : 0.0f;
    y.resize(x.shape());
    y.arr() = x.arr() * mask_.arr();
}

void Dropout::backward(const Tensor& dy, Tensor& dx) {
    if (!trained_) throw std::logic_error("dropout: backward() called before forward(training=true)");
    if (rate == 0.0f) { dx = dy; return; }
    require_same_size(dy, mask_, "dropout");
    dx.resize(mask_.shape());
    dx.arr() = dy.arr() * mask_.arr();
}

json::Value Dropout::config() const {
    json::Value c = json::Value::object();
    c["rate"] = static_cast<double>(rate);
    return c;
}

namespace {
// Resolves (start, end) for a rank; throws if the batch would be merged or the range is empty.
std::pair<size_t, size_t> flatten_range(int start, int end, size_t rank) {
    const int r = static_cast<int>(rank);
    const int s = start < 0 ? start + r : start, e = end < 0 ? end + r : end;
    if (s < 1 || e >= r || s > e)
        throw std::invalid_argument("flatten: dims " + std::to_string(start) + ".." + std::to_string(end) +
                                    " don't fit a " + std::to_string(r) + "-D input (the batch, dim 0, can't be merged)");
    return {static_cast<size_t>(s), static_cast<size_t>(e)};
}
}  // namespace

Shape Flatten::output_shape(const Shape& input) const {
    if (input.empty()) throw std::invalid_argument("flatten: empty input shape");
    if (input.size() == 1) return Shape{input[0]};
    auto [s, e] = flatten_range(start_dim, end_dim, input.size());
    Shape out;
    int64_t merged = 1;
    for (size_t i = 0; i < input.size(); ++i) {
        if (i < s || i > e) { out.push_back(input[i]); continue; }
        merged = (merged < 0 || input[i] < 0) ? -1 : merged * input[i];   // -1: unknown until the input arrives
        if (i == e) out.push_back(merged);
    }
    return out;
}

void Flatten::forward(const Tensor& x, Tensor& y, bool) {
    in_shape_ = x.shape();
    y = x;
    if (x.ndim() >= 2) y.reshape(output_shape(x.shape()));
}

void Flatten::backward(const Tensor& dy, Tensor& dx) {
    dx = dy;
    dx.reshape(in_shape_);
}

json::Value Flatten::config() const {
    json::Value c = json::Value::object();
    if (start_dim != 1) c["start_dim"] = start_dim;
    if (end_dim != -1) c["end_dim"] = end_dim;
    return c;
}

// ---------------------------------------------------------------------------- Layer defaults

Shape Layer::output_shape_multi(const std::vector<Shape>& inputs) const {
    if (inputs.size() != 1)
        throw std::invalid_argument(type() + ": takes 1 input, got " + std::to_string(inputs.size()));
    return output_shape(inputs[0]);
}

void Layer::forward_multi(const std::vector<const Tensor*>& inputs, Tensor& y, bool training) {
    if (inputs.size() != 1)
        throw std::invalid_argument(type() + ": takes 1 input, got " + std::to_string(inputs.size()));
    forward(*inputs[0], y, training);
}

}  // namespace nn
