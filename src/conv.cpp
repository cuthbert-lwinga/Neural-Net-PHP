#include "neuralnet/conv.h"

#include "neuralnet/ops.h"
#include "neuralnet/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace nn {

namespace {

[[noreturn]] void inference_only(const std::string& type) {
    throw std::logic_error(type + ": training this layer in C++ isn't supported yet; train in PyTorch and export");
}

// Reads "key": n or [n] (1-D) / [h, w] (2-D) into (h, w). 1-D values go to w.
void read_pair(const json::Value& e, const char* key, int dims, int64_t& h, int64_t& w) {
    const json::Value* v = e.find(key);
    if (!v) return;
    if (v->is_number()) {
        w = v->as_int();
        if (dims == 2) h = w;
        return;
    }
    if (!v->is_array() || v->size() != static_cast<size_t>(dims))
        throw std::invalid_argument(std::string(key) + " must be a number or a list of " + std::to_string(dims));
    if (dims == 1) {
        w = (*v)[0].as_int();
    } else {
        h = (*v)[0].as_int();
        w = (*v)[1].as_int();
    }
}

json::Value pair_json(int dims, int64_t h, int64_t w) {
    json::Value a = json::Value::array();
    if (dims == 2) a.push_back(h);
    a.push_back(w);
    return a;
}

void check_dims(int dims) {
    if (dims != 1 && dims != 2) throw std::invalid_argument("only 1-D and 2-D windows are supported");
}

// Plane geometry of an input: [N, C, H, W] or [N, C, L] (H = 1).
struct Geometry {
    int64_t n, c, h, w;
};

Geometry geometry(const Tensor& x, int dims, const std::string& who) {
    if (x.ndim() != dims + 2)
        throw std::invalid_argument(who + ": expects a " + std::to_string(dims + 2) + "-D input " +
                                    (dims == 2 ? "[batch, channels, height, width]" : "[batch, channels, length]") +
                                    ", got " + shape_str(x.shape()));
    return {x.dim(0), x.dim(1), dims == 2 ? x.dim(2) : 1, x.dim(-1)};
}

// Output length of a sliding window; -1 stays unknown.
int64_t window_out(int64_t in, int64_t k, int64_t s, int64_t p, int64_t d, bool ceil_mode, const std::string& who) {
    if (in < 0) return -1;
    const int64_t span = d * (k - 1) + 1;
    const int64_t room = in + 2 * p - span;
    if (room < 0)
        throw std::invalid_argument(who + ": input size " + std::to_string(in) + " is smaller than the window (" +
                                    std::to_string(span) + " with padding " + std::to_string(p) + ")");
    int64_t out = (ceil_mode ? (room + s - 1) / s : room / s) + 1;
    // PyTorch: the last window must start inside the input or the left padding.
    if (ceil_mode && (out - 1) * s >= in + p) --out;
    return out;
}

void validate_window(const Window& w, const std::string& who) {
    if (w.kh < 1 || w.kw < 1 || w.sh < 1 || w.sw < 1 || w.dh < 1 || w.dw < 1 || w.ph < 0 || w.pw < 0)
        throw std::invalid_argument(who + ": kernel, stride and dilation must be >= 1 and padding >= 0");
}

}  // namespace

Window window_from_config(const json::Value& e, int dims, bool stride_defaults_to_kernel) {
    check_dims(dims);
    Window w;
    read_pair(e, "kernel_size", dims, w.kh, w.kw);
    if (stride_defaults_to_kernel) {
        w.sh = w.kh;
        w.sw = w.kw;
    }
    read_pair(e, "stride", dims, w.sh, w.sw);
    read_pair(e, "padding", dims, w.ph, w.pw);
    read_pair(e, "dilation", dims, w.dh, w.dw);
    return w;
}

void window_to_config(const Window& w, int dims, json::Value& out, bool with_dilation) {
    out["kernel_size"] = pair_json(dims, w.kh, w.kw);
    out["stride"] = pair_json(dims, w.sh, w.sw);
    out["padding"] = pair_json(dims, w.ph, w.pw);
    if (with_dilation) out["dilation"] = pair_json(dims, w.dh, w.dw);
}

// ============================================================================ Conv

Conv::Conv(int d, int64_t in_channels, int64_t out_channels, Window win, int64_t g) : dims(d), window(win), groups(g) {
    check_dims(dims);
    validate_window(window, type());
    if (dims == 1 && (window.kh != 1 || window.sh != 1 || window.ph != 0 || window.dh != 1))
        throw std::invalid_argument("conv1d: height settings must stay at their defaults");
    if (in_channels < 1 || out_channels < 1 || groups < 1 || in_channels % groups || out_channels % groups)
        throw std::invalid_argument(type() + ": channels must be positive and divisible by groups");
    if (dims == 2) weight.resize({out_channels, in_channels / groups, window.kh, window.kw});
    else weight.resize({out_channels, in_channels / groups, window.kw});
    weight.zero();
    bias = Tensor({out_channels}, 0.0f);
}

std::unique_ptr<Conv> Conv::from_config(int dims, const json::Value& e) {
    return std::make_unique<Conv>(dims, e.at("in_channels").as_int(), e.at("out_channels").as_int(),
                                  window_from_config(e, dims, false), static_cast<int64_t>(e.get_number("groups", 1)));
}

Shape Conv::output_shape(const Shape& in) const {
    if (in.size() != static_cast<size_t>(dims + 2) || in[1] != in_channels())
        throw std::invalid_argument(type() + ": expects [batch, " + std::to_string(in_channels()) +
                                    (dims == 2 ? ", height, width]" : ", length]") + ", input is " + shape_str(in));
    const int64_t ow = window_out(in.back(), window.kw, window.sw, window.pw, window.dw, false, type());
    if (dims == 1) return {in[0], out_channels(), ow};
    return {in[0], out_channels(), window_out(in[2], window.kh, window.sh, window.ph, window.dh, false, type()), ow};
}

namespace {

// Unfold one group's input planes [C, H, W] into columns [C * kh * kw, OH * OW].
void im2col(const float* x, int64_t C, int64_t H, int64_t W, const Window& w, int64_t OH, int64_t OW, float* col) {
    const int64_t rows = C * w.kh * w.kw, P = OH * OW;
    ThreadPool::global().parallel_for(rows, std::max<int64_t>(1, 16384 / std::max<int64_t>(1, P)), [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t c = r / (w.kh * w.kw), ki = (r / w.kw) % w.kh, kj = r % w.kw;
            const float* src = x + c * H * W;
            float* dst = col + r * P;
            for (int64_t oh = 0; oh < OH; ++oh) {
                const int64_t ih = oh * w.sh - w.ph + ki * w.dh;
                float* row = dst + oh * OW;
                if (ih < 0 || ih >= H) {
                    std::fill(row, row + OW, 0.0f);
                    continue;
                }
                const float* srow = src + ih * W;
                const int64_t off = kj * w.dw - w.pw;
                for (int64_t ow = 0; ow < OW; ++ow) {
                    const int64_t iw = ow * w.sw + off;
                    row[ow] = (iw >= 0 && iw < W) ? srow[iw] : 0.0f;
                }
            }
        }
    });
}

}  // namespace

void Conv::forward(const Tensor& x, Tensor& y, bool) {
    const Geometry g = geometry(x, dims, type());
    if (g.c != in_channels())
        throw std::invalid_argument(type() + ": expects " + std::to_string(in_channels()) + " channels, got " + shape_str(x.shape()));
    const int64_t OW = window_out(g.w, window.kw, window.sw, window.pw, window.dw, false, type());
    const int64_t OH = dims == 2 ? window_out(g.h, window.kh, window.sh, window.ph, window.dh, false, type()) : 1;
    const int64_t Cout = out_channels(), Cin_g = g.c / groups, Cout_g = Cout / groups;
    const int64_t K = Cin_g * window.kh * window.kw, P = OH * OW, HW = g.h * g.w;
    if (dims == 2) y.resize({g.n, Cout, OH, OW});
    else y.resize({g.n, Cout, OW});

    const float* xd = x.data();
    const float* wd = weight.data();
    const float* bd = bias.data();
    float* yd = y.data();
    ThreadPool& pool = ThreadPool::global();

    // Depthwise (one input channel per group): direct loops, one output plane per task.
    if (Cin_g == 1 && groups > 1) {
        const Window w = window;
        pool.parallel_for(g.n * Cout, std::max<int64_t>(1, 4096 / std::max<int64_t>(1, P * K)), [&](int64_t a, int64_t b) {
            for (int64_t plane = a; plane < b; ++plane) {
                const int64_t n = plane / Cout, oc = plane % Cout, ic = oc / Cout_g;
                const float* src = xd + (n * g.c + ic) * HW;
                const float* kern = wd + oc * K;
                float* dst = yd + plane * P;
                for (int64_t oh = 0; oh < OH; ++oh)
                    for (int64_t ow = 0; ow < OW; ++ow) {
                        float s = bd[oc];
                        for (int64_t ki = 0; ki < w.kh; ++ki) {
                            const int64_t ih = oh * w.sh - w.ph + ki * w.dh;
                            if (ih < 0 || ih >= g.h) continue;
                            for (int64_t kj = 0; kj < w.kw; ++kj) {
                                const int64_t iw = ow * w.sw - w.pw + kj * w.dw;
                                if (iw >= 0 && iw < g.w) s += kern[ki * w.kw + kj] * src[ih * g.w + iw];
                            }
                        }
                        dst[oh * OW + ow] = s;
                    }
            }
        });
        return;
    }

    // General case: im2col + one matrix multiply per group. A 1x1, stride-1, unpadded
    // convolution is already a matrix multiply on the input, so it skips im2col.
    const bool pointwise = window.kh == 1 && window.kw == 1 && window.sh == 1 && window.sw == 1 && window.ph == 0 && window.pw == 0;
    auto run_sample = [&](int64_t n, std::vector<float>& col) {
        const float* xn = xd + n * g.c * HW;
        float* yn = yd + n * Cout * P;
        for (int64_t grp = 0; grp < groups; ++grp) {
            const float* B = xn + grp * Cin_g * HW;
            if (!pointwise) {
                col.resize(static_cast<size_t>(K * P));
                im2col(B, Cin_g, g.h, g.w, window, OH, OW, col.data());
                B = col.data();
            }
            ops::gemm(wd + grp * Cout_g * K, B, yn + grp * Cout_g * P, Cout_g, P, K, false, false, false);
        }
        for (int64_t oc = 0; oc < Cout; ++oc) {
            float* p = yn + oc * P;
            const float b = bd[oc];
            for (int64_t i = 0; i < P; ++i) p[i] += b;
        }
    };
    // Many samples: one sample per thread at a time (the matrix multiplies then run single-threaded).
    // Few samples: one after another, and each multiply uses the whole pool.
    if (g.n >= static_cast<int64_t>(pool.concurrency()) && g.n > 1) {
        pool.parallel_for(g.n, 1, [&](int64_t a, int64_t b) {
            std::vector<float> col;
            for (int64_t n = a; n < b; ++n) run_sample(n, col);
        });
    } else {
        for (int64_t n = 0; n < g.n; ++n) run_sample(n, col_);
    }
}

void Conv::backward(const Tensor&, Tensor&) { inference_only(type()); }

std::vector<Param> Conv::params() { return {{"weight", &weight, nullptr}, {"bias", &bias, nullptr}}; }

json::Value Conv::config() const {
    json::Value c = json::Value::object();
    c["in_channels"] = in_channels();
    c["out_channels"] = out_channels();
    window_to_config(window, dims, c, true);
    c["groups"] = groups;
    return c;
}

// ============================================================================ Pool

Pool::Pool(int d, Mode m, Window win, bool ceil, bool include_pad)
    : dims(d), mode(m), window(win), ceil_mode(ceil), count_include_pad(include_pad) {
    check_dims(dims);
    validate_window(window, type());
    if (mode == Mode::Avg && (window.dh != 1 || window.dw != 1)) throw std::invalid_argument(type() + ": dilation is not supported");
    if (window.ph * 2 > window.kh || window.pw * 2 > window.kw)
        throw std::invalid_argument(type() + ": padding must be at most half the kernel size");
}

std::unique_ptr<Pool> Pool::from_config(int dims, Mode mode, const json::Value& e) {
    return std::make_unique<Pool>(dims, mode, window_from_config(e, dims, true), e.get_bool("ceil_mode", false),
                                  e.get_bool("count_include_pad", true));
}

std::string Pool::type() const {
    return std::string(mode == Mode::Max ? "max_pool" : "avg_pool") + (dims == 1 ? "1d" : "2d");
}

Shape Pool::output_shape(const Shape& in) const {
    if (in.size() != static_cast<size_t>(dims + 2))
        throw std::invalid_argument(type() + ": expects a " + std::to_string(dims + 2) + "-D input, got " + shape_str(in));
    Shape out = in;
    out.back() = window_out(in.back(), window.kw, window.sw, window.pw, window.dw, ceil_mode, type());
    if (dims == 2) out[2] = window_out(in[2], window.kh, window.sh, window.ph, window.dh, ceil_mode, type());
    return out;
}

void Pool::forward(const Tensor& x, Tensor& y, bool) {
    const Geometry g = geometry(x, dims, type());
    const Window w = window;
    const int64_t OW = window_out(g.w, w.kw, w.sw, w.pw, w.dw, ceil_mode, type());
    const int64_t OH = dims == 2 ? window_out(g.h, w.kh, w.sh, w.ph, w.dh, ceil_mode, type()) : 1;
    Shape ys = x.shape();
    ys.back() = OW;
    if (dims == 2) ys[2] = OH;
    y.resize(ys);
    const int64_t planes = g.n * g.c, HW = g.h * g.w, P = OH * OW;
    const float* xd = x.data();
    float* yd = y.data();
    const bool is_max = mode == Mode::Max, include_pad = count_include_pad;

    ThreadPool::global().parallel_for(planes, std::max<int64_t>(1, 8192 / std::max<int64_t>(1, P * w.kh * w.kw)), [&](int64_t a, int64_t b) {
        for (int64_t plane = a; plane < b; ++plane) {
            const float* src = xd + plane * HW;
            float* dst = yd + plane * P;
            for (int64_t oh = 0; oh < OH; ++oh)
                for (int64_t ow = 0; ow < OW; ++ow) {
                    if (is_max) {
                        float m = -std::numeric_limits<float>::infinity();
                        for (int64_t ki = 0; ki < w.kh; ++ki) {
                            const int64_t ih = oh * w.sh - w.ph + ki * w.dh;
                            if (ih < 0 || ih >= g.h) continue;
                            for (int64_t kj = 0; kj < w.kw; ++kj) {
                                const int64_t iw = ow * w.sw - w.pw + kj * w.dw;
                                if (iw < 0 || iw >= g.w) continue;
                                const float v = src[ih * g.w + iw];
                                if (v > m || std::isnan(v)) m = v;
                            }
                        }
                        dst[oh * OW + ow] = m;
                    } else {
                        // PyTorch's divisor: the window clipped to input + padding (count_include_pad)
                        // or to the input alone.
                        int64_t h0 = oh * w.sh - w.ph, w0 = ow * w.sw - w.pw;
                        int64_t h1 = std::min(h0 + w.kh, g.h + w.ph), w1 = std::min(w0 + w.kw, g.w + w.pw);
                        const int64_t padded = (h1 - h0) * (w1 - w0);
                        h0 = std::max<int64_t>(h0, 0);
                        w0 = std::max<int64_t>(w0, 0);
                        h1 = std::min(h1, g.h);
                        w1 = std::min(w1, g.w);
                        float s = 0.0f;
                        for (int64_t ih = h0; ih < h1; ++ih)
                            for (int64_t iw = w0; iw < w1; ++iw) s += src[ih * g.w + iw];
                        const int64_t div = include_pad ? padded : (h1 - h0) * (w1 - w0);
                        dst[oh * OW + ow] = div > 0 ? s / static_cast<float>(div) : 0.0f;
                    }
                }
        }
    });
}

void Pool::backward(const Tensor&, Tensor&) { inference_only(type()); }

json::Value Pool::config() const {
    json::Value c = json::Value::object();
    window_to_config(window, dims, c, mode == Mode::Max);
    c["ceil_mode"] = ceil_mode;
    if (mode == Mode::Avg) c["count_include_pad"] = count_include_pad;
    return c;
}

// ============================================================================ AdaptivePool

AdaptivePool::AdaptivePool(int d, Pool::Mode m, int64_t oh, int64_t ow) : dims(d), mode(m), out_h(dims == 2 ? oh : 1), out_w(ow) {
    check_dims(dims);
    if (out_h < 1 || out_w < 1) throw std::invalid_argument(type() + ": output size must be >= 1");
}

std::string AdaptivePool::type() const {
    return std::string(mode == Pool::Mode::Max ? "adaptive_max_pool" : "adaptive_avg_pool") + (dims == 1 ? "1d" : "2d");
}

Shape AdaptivePool::output_shape(const Shape& in) const {
    if (in.size() != static_cast<size_t>(dims + 2))
        throw std::invalid_argument(type() + ": expects a " + std::to_string(dims + 2) + "-D input, got " + shape_str(in));
    Shape out = in;
    out.back() = out_w;
    if (dims == 2) out[2] = out_h;
    return out;
}

void AdaptivePool::forward(const Tensor& x, Tensor& y, bool) {
    const Geometry g = geometry(x, dims, type());
    Shape ys = x.shape();
    ys.back() = out_w;
    if (dims == 2) ys[2] = out_h;
    y.resize(ys);
    const int64_t OH = out_h, OW = out_w, HW = g.h * g.w, P = OH * OW;
    const float* xd = x.data();
    float* yd = y.data();
    const bool is_max = mode == Pool::Mode::Max;
    ThreadPool::global().parallel_for(g.n * g.c, std::max<int64_t>(1, 8192 / std::max<int64_t>(1, HW)), [&](int64_t a, int64_t b) {
        for (int64_t plane = a; plane < b; ++plane) {
            const float* src = xd + plane * HW;
            float* dst = yd + plane * P;
            for (int64_t oh = 0; oh < OH; ++oh) {
                const int64_t h0 = oh * g.h / OH, h1 = ((oh + 1) * g.h + OH - 1) / OH;
                for (int64_t ow = 0; ow < OW; ++ow) {
                    const int64_t w0 = ow * g.w / OW, w1 = ((ow + 1) * g.w + OW - 1) / OW;
                    float acc = is_max ? -std::numeric_limits<float>::infinity() : 0.0f;
                    for (int64_t ih = h0; ih < h1; ++ih)
                        for (int64_t iw = w0; iw < w1; ++iw) {
                            const float v = src[ih * g.w + iw];
                            if (is_max) { if (v > acc || std::isnan(v)) acc = v; }
                            else acc += v;
                        }
                    dst[oh * OW + ow] = is_max ? acc : acc / static_cast<float>((h1 - h0) * (w1 - w0));
                }
            }
        }
    });
}

void AdaptivePool::backward(const Tensor&, Tensor&) { inference_only(type()); }

json::Value AdaptivePool::config() const {
    json::Value c = json::Value::object();
    c["output_size"] = pair_json(dims, out_h, out_w);
    return c;
}

// ============================================================================ BatchNorm

BatchNorm::BatchNorm(int64_t channels) {
    if (channels < 1) throw std::invalid_argument("batch_norm: channels must be >= 1");
    scale = Tensor({channels}, 1.0f);
    shift = Tensor({channels}, 0.0f);
}

Shape BatchNorm::output_shape(const Shape& in) const {
    if (in.size() < 2 || in[1] != scale.size())
        throw std::invalid_argument("batch_norm: expects " + std::to_string(scale.size()) + " channels in dimension 1, input is " + shape_str(in));
    return in;
}

void BatchNorm::forward(const Tensor& x, Tensor& y, bool) {
    if (x.ndim() < 2 || x.dim(1) != scale.size())
        throw std::invalid_argument("batch_norm: expects " + std::to_string(scale.size()) + " channels in dimension 1, got " + shape_str(x.shape()));
    y.resize(x.shape());
    const int64_t C = x.dim(1), inner = x.size() / (x.dim(0) * C), planes = x.dim(0) * C;
    const float* xd = x.data();
    float* yd = y.data();
    const float* sc = scale.data();
    const float* sh = shift.data();
    ThreadPool::global().parallel_for(planes, std::max<int64_t>(1, 32768 / std::max<int64_t>(1, inner)), [&](int64_t a, int64_t b) {
        for (int64_t p = a; p < b; ++p) {
            const float s = sc[p % C], t = sh[p % C];
            for (int64_t i = 0; i < inner; ++i) yd[p * inner + i] = xd[p * inner + i] * s + t;
        }
    });
}

void BatchNorm::backward(const Tensor&, Tensor&) { inference_only(type()); }

std::vector<Param> BatchNorm::params() { return {{"scale", &scale, nullptr}, {"shift", &shift, nullptr}}; }

json::Value BatchNorm::config() const {
    json::Value c = json::Value::object();
    c["channels"] = scale.size();
    return c;
}

// ============================================================================ LayerNorm

LayerNorm::LayerNorm(int64_t features, float e) : eps(e) {
    if (features < 1) throw std::invalid_argument("layer_norm: features must be >= 1");
    weight = Tensor({features}, 1.0f);
    bias = Tensor({features}, 0.0f);
}

Shape LayerNorm::output_shape(const Shape& in) const {
    if (in.size() < 2 || in.back() != weight.size())
        throw std::invalid_argument("layer_norm: expects " + std::to_string(weight.size()) + " features in the last dimension, input is " + shape_str(in));
    return in;
}

void LayerNorm::forward(const Tensor& x, Tensor& y, bool) {
    const int64_t D = weight.size();
    if (x.ndim() < 2 || x.dim(-1) != D)
        throw std::invalid_argument("layer_norm: expects " + std::to_string(D) + " features in the last dimension, got " + shape_str(x.shape()));
    y.resize(x.shape());
    const int64_t rows = x.size() / D;
    const float* xd = x.data();
    float* yd = y.data();
    const float* wd = weight.data();
    const float* bd = bias.data();
    const float e = eps;
    ThreadPool::global().parallel_for(rows, std::max<int64_t>(1, 16384 / D), [&](int64_t a, int64_t b) {
        for (int64_t r = a; r < b; ++r) {
            const float* in = xd + r * D;
            float* out = yd + r * D;
            double mean = 0.0, var = 0.0;
            for (int64_t i = 0; i < D; ++i) mean += in[i];
            mean /= static_cast<double>(D);
            for (int64_t i = 0; i < D; ++i) var += (in[i] - mean) * (in[i] - mean);
            var /= static_cast<double>(D);
            const float inv = static_cast<float>(1.0 / std::sqrt(var + e));
            const float m = static_cast<float>(mean);
            for (int64_t i = 0; i < D; ++i) out[i] = (in[i] - m) * inv * wd[i] + bd[i];
        }
    });
}

void LayerNorm::backward(const Tensor&, Tensor&) { inference_only(type()); }

std::vector<Param> LayerNorm::params() { return {{"weight", &weight, nullptr}, {"bias", &bias, nullptr}}; }

json::Value LayerNorm::config() const {
    json::Value c = json::Value::object();
    c["features"] = weight.size();
    c["eps"] = static_cast<double>(eps);
    return c;
}

}  // namespace nn
