#include "neuralnet/graph.h"

#include "neuralnet/ops.h"
#include "neuralnet/thread_pool.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>

namespace nn {

namespace {

[[noreturn]] void inference_only(const std::string& type) {
    throw std::logic_error(type + ": training this layer in C++ isn't supported yet; train in PyTorch and export");
}

// Axis in [1, rank) from a possibly negative value; the batch (0) isn't allowed.
size_t resolve_axis(int axis, size_t rank, const std::string& who) {
    const int r = static_cast<int>(rank);
    const int a = axis < 0 ? axis + r : axis;
    if (a < 1 || a >= r)
        throw std::invalid_argument(who + ": axis " + std::to_string(axis) + " doesn't fit a " + std::to_string(r) +
                                    "-D input (dim 0, the batch, can't be used)");
    return static_cast<size_t>(a);
}

json::Value ints_json(const std::vector<int>& v) {
    json::Value a = json::Value::array();
    for (int x : v) a.push_back(x);
    return a;
}

}  // namespace

// ============================================================================ broadcasting

Shape broadcast_shapes(const Shape& a, const Shape& b) {
    const size_t r = std::max(a.size(), b.size());
    Shape out(r);
    for (size_t i = 0; i < r; ++i) {
        const int64_t da = i < r - a.size() ? 1 : a[i - (r - a.size())];
        const int64_t db = i < r - b.size() ? 1 : b[i - (r - b.size())];
        if (da == db) out[i] = da;
        else if (da == 1) out[i] = db;
        else if (db == 1) out[i] = da;
        else if (da < 0) out[i] = db;
        else if (db < 0) out[i] = da;
        else throw std::invalid_argument("shapes " + shape_str(a) + " and " + shape_str(b) + " can't be broadcast together");
    }
    return out;
}

namespace {

template <class F>
void broadcast_apply(const Tensor& a, const Tensor& b, Tensor& y, F f) {
    const Shape out = broadcast_shapes(a.shape(), b.shape());
    y.resize(out);
    const int64_t total = y.size();
    if (total == 0) return;
    const float* pa = a.data();
    const float* pb = b.data();
    float* py = y.data();
    if (a.shape() == b.shape()) {
        ops::parallel_elements(total, [&](int64_t s, int64_t e) {
            for (int64_t i = s; i < e; ++i) py[i] = f(pa[i], pb[i]);
        });
        return;
    }
    // Strides per output dim (0 where an input is stretched), then merge neighbouring dims that
    // broadcast the same way so the inner loop is as long as possible.
    const size_t r = out.size();
    std::vector<int64_t> sizes(out), sa(r, 0), sb(r, 0);
    auto strides = [&](const Shape& s, std::vector<int64_t>& st) {
        int64_t acc = 1;
        for (size_t k = 0; k < s.size(); ++k) {
            const size_t i = s.size() - 1 - k, o = r - 1 - k;
            st[o] = s[i] == 1 ? 0 : acc;
            acc *= s[i];
        }
    };
    strides(a.shape(), sa);
    strides(b.shape(), sb);
    std::vector<int64_t> ms, ma, mb;
    for (size_t i = 0; i < r; ++i) {
        if (sizes[i] == 1) continue;
        if (!ms.empty() && (ma.back() == 0) == (sa[i] == 0) && (mb.back() == 0) == (sb[i] == 0) &&
            (ma.back() == 0 || ma.back() == sa[i] * sizes[i]) && (mb.back() == 0 || mb.back() == sb[i] * sizes[i])) {
            ms.back() *= sizes[i];
            if (ma.back()) ma.back() = sa[i];
            if (mb.back()) mb.back() = sb[i];
        } else {
            ms.push_back(sizes[i]);
            ma.push_back(sa[i]);
            mb.push_back(sb[i]);
        }
    }
    if (ms.empty()) {   // everything size 1
        py[0] = f(pa[0], pb[0]);
        return;
    }
    const size_t m = ms.size();
    const int64_t inner = ms[m - 1], ia = ma[m - 1], ib = mb[m - 1];
    const int64_t rows = total / inner;
    ThreadPool::global().parallel_for(rows, std::max<int64_t>(1, 16384 / inner), [&](int64_t r0, int64_t r1) {
        for (int64_t row = r0; row < r1; ++row) {
            int64_t rem = row, oa = 0, ob = 0;
            for (size_t k = m - 1; k-- > 0;) {
                const int64_t idx = rem % ms[k];
                rem /= ms[k];
                oa += idx * ma[k];
                ob += idx * mb[k];
            }
            float* dst = py + row * inner;
            const float* xa = pa + oa;
            const float* xb = pb + ob;
            for (int64_t j = 0; j < inner; ++j) dst[j] = f(xa[j * ia], xb[j * ib]);
        }
    });
}

}  // namespace

// ============================================================================ Binary

Binary::Op Binary::parse(const std::string& t) {
    if (t == "add") return Op::Add;
    if (t == "sub") return Op::Sub;
    if (t == "mul") return Op::Mul;
    if (t == "div") return Op::Div;
    throw std::invalid_argument("unknown binary op \"" + t + "\"");
}

bool Binary::known(const std::string& t) { return t == "add" || t == "sub" || t == "mul" || t == "div"; }

std::string Binary::type() const {
    switch (op) {
        case Op::Add: return "add";
        case Op::Sub: return "sub";
        case Op::Mul: return "mul";
        case Op::Div: return "div";
    }
    return "?";
}

Shape Binary::output_shape_multi(const std::vector<Shape>& in) const {
    if (in.size() < 2 || (op != Op::Add && in.size() != 2))
        throw std::invalid_argument(type() + ": takes " + (op == Op::Add ? "2 or more" : "2") + " inputs, got " + std::to_string(in.size()));
    Shape s = in[0];
    for (size_t i = 1; i < in.size(); ++i) s = broadcast_shapes(s, in[i]);
    return s;
}

void Binary::forward_multi(const std::vector<const Tensor*>& in, Tensor& y, bool) {
    output_shape_multi([&] { std::vector<Shape> s; for (auto* t : in) s.push_back(t->shape()); return s; }());
    switch (op) {
        case Op::Add: {
            broadcast_apply(*in[0], *in[1], y, [](float a, float b) { return a + b; });
            for (size_t i = 2; i < in.size(); ++i) {
                Tensor acc = y;
                broadcast_apply(acc, *in[i], y, [](float a, float b) { return a + b; });
            }
            break;
        }
        case Op::Sub: broadcast_apply(*in[0], *in[1], y, [](float a, float b) { return a - b; }); break;
        case Op::Mul: broadcast_apply(*in[0], *in[1], y, [](float a, float b) { return a * b; }); break;
        case Op::Div: broadcast_apply(*in[0], *in[1], y, [](float a, float b) { return a / b; }); break;
    }
}

void Binary::forward(const Tensor&, Tensor&, bool) {
    throw std::invalid_argument(type() + ": needs 2 inputs; add it with Model::connect()");
}

void Binary::backward(const Tensor&, Tensor&) { inference_only(type()); }

// ============================================================================ Affine

void Affine::forward(const Tensor& x, Tensor& y, bool) {
    y.resize(x.shape());
    const float a = scale, b = shift;
    const float* px = x.data();
    float* py = y.data();
    ops::parallel_elements(x.size(), [&](int64_t s, int64_t e) {
        for (int64_t i = s; i < e; ++i) py[i] = px[i] * a + b;
    });
}

void Affine::backward(const Tensor& dy, Tensor& dx) {
    dx.resize(dy.shape());
    dx.arr() = dy.arr() * scale;
}

json::Value Affine::config() const {
    json::Value c = json::Value::object();
    c["scale"] = static_cast<double>(scale);
    c["shift"] = static_cast<double>(shift);
    return c;
}

// ============================================================================ Concat

Shape Concat::output_shape_multi(const std::vector<Shape>& in) const {
    if (in.empty()) throw std::invalid_argument("concat: no inputs");
    const size_t a = resolve_axis(axis, in[0].size(), "concat");
    Shape out = in[0];
    for (size_t i = 1; i < in.size(); ++i) {
        if (in[i].size() != out.size()) throw std::invalid_argument("concat: inputs have different ranks");
        for (size_t d = 0; d < out.size(); ++d) {
            if (d == a) continue;
            if (in[i][d] != out[d] && in[i][d] >= 0 && out[d] >= 0)
                throw std::invalid_argument("concat: " + shape_str(in[0]) + " and " + shape_str(in[i]) + " differ outside axis " + std::to_string(axis));
            if (out[d] < 0) out[d] = in[i][d];
        }
        out[a] = (out[a] < 0 || in[i][a] < 0) ? -1 : out[a] + in[i][a];
    }
    return out;
}

void Concat::forward_multi(const std::vector<const Tensor*>& in, Tensor& y, bool) {
    std::vector<Shape> shapes;
    for (auto* t : in) shapes.push_back(t->shape());
    const Shape out = output_shape_multi(shapes);
    const size_t a = resolve_axis(axis, out.size(), "concat");
    y.resize(out);
    int64_t outer = 1;
    for (size_t d = 0; d < a; ++d) outer *= out[d];
    const int64_t out_inner = y.size() / std::max<int64_t>(1, outer);
    int64_t offset = 0;
    for (const Tensor* t : in) {
        const int64_t inner = t->size() / std::max<int64_t>(1, outer);
        const float* src = t->data();
        float* dst = y.data();
        const int64_t off = offset;
        ThreadPool::global().parallel_for(outer, std::max<int64_t>(1, 32768 / std::max<int64_t>(1, inner)), [&](int64_t o0, int64_t o1) {
            for (int64_t o = o0; o < o1; ++o) std::copy(src + o * inner, src + (o + 1) * inner, dst + o * out_inner + off);
        });
        offset += inner;
    }
}

void Concat::forward(const Tensor& x, Tensor& y, bool) { y = x; }   // one input: unchanged

void Concat::backward(const Tensor&, Tensor&) { inference_only(type()); }

json::Value Concat::config() const {
    json::Value c = json::Value::object();
    c["axis"] = axis;
    return c;
}

// ============================================================================ Slice

Slice::Slice(int axis_, int64_t start_, int64_t end_, int64_t step_) : axis(axis_), start(start_), end(end_), step(step_) {
    if (step < 1) throw std::invalid_argument("slice: step must be >= 1");
}

namespace {
// Python slice semantics: returns (first, count).
std::pair<int64_t, int64_t> slice_range(int64_t n, int64_t start, int64_t end, int64_t step) {
    auto fix = [n](int64_t v) {
        if (v == Slice::kEnd) return n;
        if (v < 0) v += n;
        return std::min(std::max<int64_t>(v, 0), n);
    };
    const int64_t s = fix(start), e = fix(end);
    const int64_t count = e > s ? (e - s + step - 1) / step : 0;
    return {s, count};
}
}  // namespace

Shape Slice::output_shape(const Shape& in) const {
    const size_t a = resolve_axis(axis, in.size(), "slice");
    Shape out = in;
    if (in[a] >= 0) out[a] = slice_range(in[a], start, end, step).second;
    else if (start >= 0 && end != kEnd && end >= 0) out[a] = std::max<int64_t>(0, (end - start + step - 1) / step);
    else out[a] = -1;
    return out;
}

void Slice::forward(const Tensor& x, Tensor& y, bool) {
    const size_t a = resolve_axis(axis, static_cast<size_t>(x.ndim()), "slice");
    const auto [first, count] = slice_range(x.dim(static_cast<int>(a)), start, end, step);
    Shape out = x.shape();
    out[a] = count;
    y.resize(out);
    int64_t outer = 1, inner = 1;
    for (size_t d = 0; d < a; ++d) outer *= x.shape()[d];
    for (size_t d = a + 1; d < out.size(); ++d) inner *= x.shape()[d];
    const int64_t n = x.shape()[a];
    const float* src = x.data();
    float* dst = y.data();
    const int64_t st = step;
    for (int64_t o = 0; o < outer; ++o)
        for (int64_t i = 0; i < count; ++i) {
            const float* s = src + (o * n + first + i * st) * inner;
            std::copy(s, s + inner, dst + (o * count + i) * inner);
        }
}

void Slice::backward(const Tensor&, Tensor&) { inference_only(type()); }

json::Value Slice::config() const {
    json::Value c = json::Value::object();
    c["axis"] = axis;
    c["start"] = start;
    c["end"] = end == kEnd ? json::Value() : json::Value(end);
    if (step != 1) c["step"] = step;
    return c;
}

// ============================================================================ Constant

void Constant::backward(const Tensor&, Tensor&) { inference_only(type()); }

json::Value Constant::config() const { return json::Value::object(); }

// ============================================================================ Reshape

Shape Reshape::output_shape(const Shape& in) const {
    if (in.empty()) throw std::invalid_argument("reshape: empty input");
    int64_t known = 1, free_dims = 0, total = 1;
    bool total_known = true;
    for (size_t i = 1; i < in.size(); ++i) {
        if (in[i] < 0) total_known = false;
        else total *= in[i];
    }
    for (int64_t d : shape) {
        if (d < 0) ++free_dims;
        else known *= d;
    }
    if (free_dims > 1) throw std::invalid_argument("reshape: at most one size may be -1");
    Shape out{in[0]};
    for (int64_t d : shape) {
        if (d >= 0) out.push_back(d);
        else out.push_back(total_known && known > 0 ? total / known : -1);
    }
    if (total_known && free_dims == 0 && known != total)
        throw std::invalid_argument("reshape: can't reshape " + shape_str(in) + " to [batch, " + shape_str(shape).substr(1));
    if (total_known && free_dims == 1 && known > 0 && total % known)
        throw std::invalid_argument("reshape: " + shape_str(in) + " doesn't divide into " + shape_str(shape));
    return out;
}

void Reshape::forward(const Tensor& x, Tensor& y, bool) {
    y = x;
    y.reshape(output_shape(x.shape()));
}

void Reshape::backward(const Tensor&, Tensor&) { inference_only(type()); }

json::Value Reshape::config() const {
    json::Value c = json::Value::object();
    json::Value a = json::Value::array();
    for (int64_t d : shape) a.push_back(d);
    c["shape"] = a;
    return c;
}

// ============================================================================ Permute

Permute::Permute(std::vector<int> d) : dims(std::move(d)) {
    std::vector<int> sorted = dims;
    std::sort(sorted.begin(), sorted.end());
    for (size_t i = 0; i < sorted.size(); ++i)
        if (sorted[i] != static_cast<int>(i)) throw std::invalid_argument("permute: dims must be a reordering of 0..n-1");
    if (dims.empty() || dims[0] != 0) throw std::invalid_argument("permute: the batch (dim 0) must stay first");
}

Shape Permute::output_shape(const Shape& in) const {
    if (in.size() != dims.size())
        throw std::invalid_argument("permute: has " + std::to_string(dims.size()) + " dims, input is " + shape_str(in));
    Shape out(in.size());
    for (size_t i = 0; i < dims.size(); ++i) out[i] = in[static_cast<size_t>(dims[i])];
    return out;
}

void Permute::forward(const Tensor& x, Tensor& y, bool) {
    const Shape out = output_shape(x.shape());
    if (out.size() < 2 || x.size() == 0) { y = x; return; }
    y.resize(out);
    const size_t r = out.size();
    std::vector<int64_t> in_strides(r);
    int64_t acc = 1;
    for (size_t k = r; k-- > 0;) {
        in_strides[k] = acc;
        acc *= x.shape()[k];
    }
    std::vector<int64_t> st(r);   // input stride for each output dim
    for (size_t i = 0; i < r; ++i) st[i] = in_strides[static_cast<size_t>(dims[i])];
    const int64_t per_batch = x.size() / std::max<int64_t>(1, x.dim(0));
    const float* src = x.data();
    float* dst = y.data();
    const int64_t inner = out[r - 1], inner_stride = st[r - 1];
    ThreadPool::global().parallel_for(x.dim(0), 1, [&](int64_t b0, int64_t b1) {
        std::vector<int64_t> idx(r, 0);
        for (int64_t b = b0; b < b1; ++b) {
            const float* sb = src + b * per_batch;
            float* db = dst + b * per_batch;
            std::fill(idx.begin(), idx.end(), 0);
            for (int64_t row = 0; row < per_batch / std::max<int64_t>(1, inner); ++row) {
                int64_t off = 0;
                for (size_t k = 1; k + 1 < r; ++k) off += idx[k] * st[k];
                const float* s = sb + off;
                float* d = db + row * inner;
                for (int64_t j = 0; j < inner; ++j) d[j] = s[j * inner_stride];
                for (size_t k = r - 1; k-- > 1;) {   // next row index (dims 1..r-2)
                    if (++idx[k] < out[k]) break;
                    idx[k] = 0;
                }
            }
        }
    });
}

void Permute::backward(const Tensor&, Tensor&) { inference_only(type()); }

json::Value Permute::config() const {
    json::Value c = json::Value::object();
    c["dims"] = ints_json(dims);
    return c;
}

// ============================================================================ Pad

Pad::Pad(std::vector<std::pair<int64_t, int64_t>> p, float v) : pads(std::move(p)), value(v) {
    if (pads.empty()) throw std::invalid_argument("pad: no dimensions given");
    for (const auto& [a, b] : pads)
        if (a < 0 || b < 0) throw std::invalid_argument("pad: negative padding (cropping) isn't supported");
}

Shape Pad::output_shape(const Shape& in) const {
    if (in.size() < pads.size() + 1)
        throw std::invalid_argument("pad: " + std::to_string(pads.size()) + " padded dimensions don't fit input " + shape_str(in));
    Shape out = in;
    for (size_t i = 0; i < pads.size(); ++i) out[i + 1] += pads[i].first + pads[i].second;
    return out;
}

void Pad::forward(const Tensor& x, Tensor& y, bool) {
    const Shape in = x.shape(), out = output_shape(in);
    y.resize(out);
    y.fill(value);
    const size_t nd = in.size();
    std::vector<int64_t> before(nd, 0), out_stride(nd, 1);
    for (size_t i = 0; i < pads.size(); ++i) before[i + 1] = pads[i].first;
    for (size_t d = nd - 1; d > 0; --d) out_stride[d - 1] = out_stride[d] * out[d];
    const int64_t row = in[nd - 1], rows = x.size() / std::max<int64_t>(row, 1);
    ThreadPool::global().parallel_for(rows, std::max<int64_t>(1, 8192 / std::max<int64_t>(row, 1)), [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            int64_t rem = r, off = before[nd - 1];
            for (size_t d = nd - 1; d-- > 0;) {
                const int64_t i = rem % in[d];
                rem /= in[d];
                off += (i + before[d]) * out_stride[d];
            }
            std::copy(x.data() + r * row, x.data() + (r + 1) * row, y.data() + off);
        }
    });
}

void Pad::backward(const Tensor&, Tensor&) { inference_only(type()); }

json::Value Pad::config() const {
    json::Value c = json::Value::object(), p = json::Value::array();
    for (const auto& [a, b] : pads) {
        json::Value pair = json::Value::array();
        pair.push_back(a);
        pair.push_back(b);
        p.push_back(pair);
    }
    c["pads"] = p;
    c["value"] = static_cast<double>(value);
    return c;
}

// ============================================================================ Upsample

Upsample::Upsample(std::string m, double sh, double sw, int64_t h, int64_t w, bool ac)
    : mode(std::move(m)), scale_h(sh), scale_w(sw), size_h(h), size_w(w), align_corners(ac) {
    if (mode != "nearest" && mode != "bilinear") throw std::invalid_argument("upsample: mode must be \"nearest\" or \"bilinear\"");
    if ((size_h <= 0 || size_w <= 0) && (scale_h <= 0 || scale_w <= 0))
        throw std::invalid_argument("upsample: give positive scale factors or an output size");
}

Shape Upsample::output_shape(const Shape& in) const {
    if (in.size() != 4) throw std::invalid_argument("upsample: expects [batch, channels, height, width], input is " + shape_str(in));
    Shape out = in;
    out[2] = size_h > 0 ? size_h : (in[2] < 0 ? -1 : static_cast<int64_t>(std::floor(static_cast<double>(in[2]) * scale_h)));
    out[3] = size_w > 0 ? size_w : (in[3] < 0 ? -1 : static_cast<int64_t>(std::floor(static_cast<double>(in[3]) * scale_w)));
    return out;
}

namespace {
// PyTorch's source-coordinate scale: 1/scale_factor when a factor was given, else in/out.
double coord_scale(int64_t in, int64_t out, double factor, bool align_corners) {
    if (align_corners) return out > 1 ? static_cast<double>(in - 1) / static_cast<double>(out - 1) : 0.0;
    return factor > 0 ? 1.0 / factor : static_cast<double>(in) / static_cast<double>(out);
}
}  // namespace

void resize_bilinear(const float* src, int64_t ih, int64_t iw, float* dst, int64_t oh, int64_t ow, bool align_corners,
                     double factor_h, double factor_w) {
    const float sh = static_cast<float>(coord_scale(ih, oh, factor_h, align_corners));
    const float sw = static_cast<float>(coord_scale(iw, ow, factor_w, align_corners));
    auto source = [align_corners](int64_t d, float scale) {
        if (align_corners) return scale * static_cast<float>(d);
        const float s = scale * (static_cast<float>(d) + 0.5f) - 0.5f;
        return s < 0.0f ? 0.0f : s;
    };
    for (int64_t y = 0; y < oh; ++y) {
        const float fy = source(y, sh);
        const int64_t y0 = std::min<int64_t>(static_cast<int64_t>(fy), ih - 1);
        const int64_t y1 = y0 + (y0 < ih - 1 ? 1 : 0);
        const float ly = fy - static_cast<float>(y0), hy = 1.0f - ly;
        for (int64_t x = 0; x < ow; ++x) {
            const float fx = source(x, sw);
            const int64_t x0 = std::min<int64_t>(static_cast<int64_t>(fx), iw - 1);
            const int64_t x1 = x0 + (x0 < iw - 1 ? 1 : 0);
            const float lx = fx - static_cast<float>(x0), hx = 1.0f - lx;
            dst[y * ow + x] = hy * (hx * src[y0 * iw + x0] + lx * src[y0 * iw + x1]) +
                              ly * (hx * src[y1 * iw + x0] + lx * src[y1 * iw + x1]);
        }
    }
}

void Upsample::forward(const Tensor& x, Tensor& y, bool) {
    const Shape out = output_shape(x.shape());
    if (out[2] < 1 || out[3] < 1) throw std::invalid_argument("upsample: output would be empty");
    y.resize(out);
    const int64_t ih = x.dim(2), iw = x.dim(3), oh = out[2], ow = out[3];
    const int64_t planes = x.dim(0) * x.dim(1);
    const double fh = size_h > 0 ? 0.0 : scale_h, fw = size_w > 0 ? 0.0 : scale_w;
    const float* src = x.data();
    float* dst = y.data();
    const bool nearest = mode == "nearest";
    const float nh = static_cast<float>(coord_scale(ih, oh, fh, false)), nw = static_cast<float>(coord_scale(iw, ow, fw, false));
    ThreadPool::global().parallel_for(planes, std::max<int64_t>(1, 16384 / std::max<int64_t>(1, oh * ow)), [&](int64_t p0, int64_t p1) {
        for (int64_t p = p0; p < p1; ++p) {
            const float* s = src + p * ih * iw;
            float* d = dst + p * oh * ow;
            if (nearest) {
                for (int64_t yy = 0; yy < oh; ++yy) {
                    const int64_t sy = std::min<int64_t>(static_cast<int64_t>(std::floor(static_cast<float>(yy) * nh)), ih - 1);
                    for (int64_t xx = 0; xx < ow; ++xx) {
                        const int64_t sx = std::min<int64_t>(static_cast<int64_t>(std::floor(static_cast<float>(xx) * nw)), iw - 1);
                        d[yy * ow + xx] = s[sy * iw + sx];
                    }
                }
            } else {
                resize_bilinear(s, ih, iw, d, oh, ow, align_corners, fh, fw);
            }
        }
    });
}

void Upsample::backward(const Tensor&, Tensor&) { inference_only(type()); }

json::Value Upsample::config() const {
    json::Value c = json::Value::object();
    c["mode"] = mode;
    if (size_h > 0) {
        json::Value s = json::Value::array();
        s.push_back(size_h);
        s.push_back(size_w);
        c["size"] = s;
    } else {
        json::Value s = json::Value::array();
        s.push_back(scale_h);
        s.push_back(scale_w);
        c["scale_factor"] = s;
    }
    if (mode == "bilinear") c["align_corners"] = align_corners;
    return c;
}

// ============================================================================ ReduceMean

namespace {
std::vector<size_t> resolved(const std::vector<int>& dims, size_t rank) {
    std::vector<size_t> out;
    for (int d : dims) out.push_back(resolve_axis(d, rank, "mean"));
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}
}  // namespace

Shape ReduceMean::output_shape(const Shape& in) const {
    const auto ds = resolved(dims, in.size());
    Shape out;
    for (size_t i = 0; i < in.size(); ++i) {
        const bool reduced = std::find(ds.begin(), ds.end(), i) != ds.end();
        if (!reduced) out.push_back(in[i]);
        else if (keepdim) out.push_back(1);
    }
    return out;
}

void ReduceMean::forward(const Tensor& x, Tensor& y, bool) {
    const size_t r = static_cast<size_t>(x.ndim());
    const auto ds = resolved(dims, r);
    y.resize(output_shape(x.shape()));
    y.zero();
    // Accumulate each input element into its output slot (dims in ds collapse).
    std::vector<int64_t> out_stride(r, 0);
    int64_t acc = 1, count = 1;
    for (size_t k = r; k-- > 0;) {
        const bool reduced = std::find(ds.begin(), ds.end(), k) != ds.end();
        if (reduced) count *= x.shape()[k];
        else {
            out_stride[k] = acc;
            acc *= x.shape()[k];
        }
    }
    std::vector<double> sums(static_cast<size_t>(y.size()), 0.0);
    std::vector<int64_t> idx(r, 0);
    for (int64_t i = 0; i < x.size(); ++i) {
        int64_t o = 0;
        for (size_t k = 0; k < r; ++k) o += idx[k] * out_stride[k];
        sums[static_cast<size_t>(o)] += x[i];
        for (size_t k = r; k-- > 0;) {
            if (++idx[k] < x.shape()[k]) break;
            idx[k] = 0;
        }
    }
    for (int64_t i = 0; i < y.size(); ++i) y[i] = static_cast<float>(sums[static_cast<size_t>(i)] / static_cast<double>(count));
}

void ReduceMean::backward(const Tensor&, Tensor&) { inference_only(type()); }

json::Value ReduceMean::config() const {
    json::Value c = json::Value::object();
    c["dims"] = ints_json(dims);
    c["keepdim"] = keepdim;
    return c;
}

}  // namespace nn
