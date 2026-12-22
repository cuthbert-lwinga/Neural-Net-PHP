#include "neuralnet/recurrent.h"

#include "neuralnet/ops.h"
#include "neuralnet/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace nn {

namespace {

[[noreturn]] void inference_only(const std::string& type) {
    throw std::logic_error(type + ": training this layer in C++ isn't supported yet; train in PyTorch and export");
}

inline float sigmoid(float v) { return 1.0f / (1.0f + std::exp(-v)); }

}  // namespace

// ============================================================================ Embedding

Embedding::Embedding(int64_t num, int64_t dim) {
    if (num < 1 || dim < 1) throw std::invalid_argument("embedding: sizes must be >= 1");
    weight = Tensor({num, dim}, 0.0f);
}

Shape Embedding::output_shape(const Shape& in) const {
    if (in.empty()) throw std::invalid_argument("embedding: empty input shape");
    Shape out = in;
    out.push_back(embedding_dim());
    return out;
}

void Embedding::forward(const Tensor& x, Tensor& y, bool) {
    if (x.ndim() < 1) throw std::invalid_argument("embedding: empty input");
    const int64_t D = embedding_dim(), V = num_embeddings();
    Shape ys = x.shape();
    ys.push_back(D);
    y.resize(ys);
    for (int64_t i = 0; i < x.size(); ++i) {
        const float v = x[i];
        const int64_t id = static_cast<int64_t>(v);
        if (!(v >= 0.0f) || static_cast<float>(id) != v || id >= V)
            throw std::invalid_argument("embedding: input " + std::to_string(v) + " at position " + std::to_string(i) +
                                        " is not a token id in [0, " + std::to_string(V) + ")");
        std::copy(weight.data() + id * D, weight.data() + (id + 1) * D, y.data() + i * D);
    }
}

void Embedding::backward(const Tensor&, Tensor&) { inference_only(type()); }

std::vector<Param> Embedding::params() { return {{"weight", &weight, nullptr}}; }

json::Value Embedding::config() const {
    json::Value c = json::Value::object();
    c["num_embeddings"] = num_embeddings();
    c["embedding_dim"] = embedding_dim();
    return c;
}

// ============================================================================ Recurrent

Recurrent::Recurrent(Cell c, int64_t in, int64_t hidden, int64_t layers, bool bidir)
    : cell(c), input_size(in), hidden_size(hidden), num_layers(layers), bidirectional(bidir) {
    if (in < 1 || hidden < 1 || layers < 1) throw std::invalid_argument(type() + ": sizes must be >= 1");
    const int64_t G = gates() * hidden, D = directions();
    for (int64_t l = 0; l < layers; ++l)
        for (int64_t d = 0; d < D; ++d) {
            weight_ih.emplace_back(Shape{G, l == 0 ? in : hidden * D});
            weight_hh.emplace_back(Shape{G, hidden});
            bias_ih.emplace_back(Shape{G});
            bias_hh.emplace_back(Shape{G});
        }
}

std::unique_ptr<Recurrent> Recurrent::from_config(const std::string& type, const json::Value& e) {
    Cell c;
    if (type == "lstm") c = Cell::LSTM;
    else if (type == "gru") c = Cell::GRU;
    else if (type == "rnn") {
        const std::string nl = e.get_string("nonlinearity", "tanh");
        if (nl == "tanh") c = Cell::RNNTanh;
        else if (nl == "relu") c = Cell::RNNReLU;
        else throw std::invalid_argument("rnn: nonlinearity must be \"tanh\" or \"relu\"");
    } else {
        throw std::invalid_argument("not a recurrent layer: " + type);
    }
    return std::make_unique<Recurrent>(c, e.at("input_size").as_int(), e.at("hidden_size").as_int(),
                                       static_cast<int64_t>(e.get_number("num_layers", 1)), e.get_bool("bidirectional", false));
}

std::string Recurrent::type() const {
    return cell == Cell::LSTM ? "lstm" : cell == Cell::GRU ? "gru" : "rnn";
}

Shape Recurrent::output_shape(const Shape& in) const {
    if (in.size() != 3 || in[2] != input_size)
        throw std::invalid_argument(type() + ": expects [batch, time, " + std::to_string(input_size) + "], input is " + shape_str(in));
    return {in[0], in[1], hidden_size * directions()};
}

// One direction of one layer. in: [N, T, F]; writes columns [d*H, (d+1)*H) of out [N, T, D*H].
void Recurrent::run_direction(const Tensor& in, Tensor& out, int64_t layer, int d) {
    const int64_t N = in.dim(0), T = in.dim(1), F = in.dim(2), H = hidden_size, G = gates() * H;
    const int64_t width = out.dim(2);
    const size_t idx = static_cast<size_t>(layer * directions() + d);
    const Tensor &Wih = weight_ih[idx], &Whh = weight_hh[idx], &bih = bias_ih[idx], &bhh = bias_hh[idx];
    const bool gru = cell == Cell::GRU;

    // Input part for every step at once: xp = x . W_ih^T + b_ih (+ b_hh, except GRU which needs
    // it inside the reset gate). Rows are n * T + t.
    std::vector<float> xp(static_cast<size_t>(N * T * G));
    ops::gemm(in.data(), Wih.data(), xp.data(), N * T, G, F, false, /*trans_b=*/true, false);
    for (int64_t r = 0; r < N * T; ++r) {
        float* row = xp.data() + r * G;
        for (int64_t j = 0; j < G; ++j) row[j] += bih[j] + (gru ? 0.0f : bhh[j]);
    }

    std::vector<float> h(static_cast<size_t>(N * H), 0.0f), c(cell == Cell::LSTM ? static_cast<size_t>(N * H) : 0, 0.0f);
    std::vector<float> hh(static_cast<size_t>(N * G));
    const Cell kind = cell;
    for (int64_t s = 0; s < T; ++s) {
        const int64_t t = d == 0 ? s : T - 1 - s;
        // Hidden part: hh = h . W_hh^T (+ b_hh for GRU). The state starts at zero.
        if (s == 0) std::fill(hh.begin(), hh.end(), 0.0f);
        else ops::gemm(h.data(), Whh.data(), hh.data(), N, G, H, false, /*trans_b=*/true, false);
        if (gru)
            for (int64_t n = 0; n < N; ++n)
                for (int64_t j = 0; j < G; ++j) hh[static_cast<size_t>(n * G + j)] += bhh[j];

        ThreadPool::global().parallel_for(N, std::max<int64_t>(1, 2048 / G), [&](int64_t n0, int64_t n1) {
            for (int64_t n = n0; n < n1; ++n) {
                const float* a = xp.data() + (n * T + t) * G;
                const float* b = hh.data() + n * G;
                float* hn = h.data() + n * H;
                float* o = out.data() + (n * T + t) * width + d * H;
                switch (kind) {
                    case Cell::LSTM: {
                        float* cn = c.data() + n * H;
                        for (int64_t j = 0; j < H; ++j) {
                            const float i = sigmoid(a[j] + b[j]);
                            const float f = sigmoid(a[H + j] + b[H + j]);
                            const float g = std::tanh(a[2 * H + j] + b[2 * H + j]);
                            const float og = sigmoid(a[3 * H + j] + b[3 * H + j]);
                            cn[j] = f * cn[j] + i * g;
                            hn[j] = og * std::tanh(cn[j]);
                        }
                        break;
                    }
                    case Cell::GRU:
                        for (int64_t j = 0; j < H; ++j) {
                            const float r = sigmoid(a[j] + b[j]);
                            const float z = sigmoid(a[H + j] + b[H + j]);
                            const float nn = std::tanh(a[2 * H + j] + r * b[2 * H + j]);
                            hn[j] = (1.0f - z) * nn + z * hn[j];
                        }
                        break;
                    case Cell::RNNTanh:
                        for (int64_t j = 0; j < H; ++j) hn[j] = std::tanh(a[j] + b[j]);
                        break;
                    case Cell::RNNReLU:
                        for (int64_t j = 0; j < H; ++j) hn[j] = std::max(0.0f, a[j] + b[j]);
                        break;
                }
                std::copy(hn, hn + H, o);
            }
        });
    }
}

void Recurrent::forward(const Tensor& x, Tensor& y, bool) {
    if (x.ndim() != 3 || x.dim(2) != input_size)
        throw std::invalid_argument(type() + ": expects [batch, time, " + std::to_string(input_size) + "], got " + shape_str(x.shape()));
    const int64_t N = x.dim(0), T = x.dim(1), width = hidden_size * directions();
    Tensor buf_a, buf_b;
    const Tensor* in = &x;
    for (int64_t l = 0; l < num_layers; ++l) {
        Tensor& out = (l == num_layers - 1) ? y : (l % 2 == 0 ? buf_a : buf_b);
        out.resize({N, T, width});
        if (T > 0)
            for (int d = 0; d < directions(); ++d) run_direction(*in, out, l, d);
        in = &out;
    }
}

void Recurrent::backward(const Tensor&, Tensor&) { inference_only(type()); }

std::vector<Param> Recurrent::params() {
    std::vector<Param> p;
    for (int64_t l = 0; l < num_layers; ++l)
        for (int d = 0; d < directions(); ++d) {
            const size_t i = static_cast<size_t>(l * directions() + d);
            const std::string sfx = "_l" + std::to_string(l) + (d == 1 ? "_reverse" : "");
            p.push_back({"weight_ih" + sfx, &weight_ih[i], nullptr});
            p.push_back({"weight_hh" + sfx, &weight_hh[i], nullptr});
            p.push_back({"bias_ih" + sfx, &bias_ih[i], nullptr});
            p.push_back({"bias_hh" + sfx, &bias_hh[i], nullptr});
        }
    return p;
}

json::Value Recurrent::config() const {
    json::Value c = json::Value::object();
    c["input_size"] = input_size;
    c["hidden_size"] = hidden_size;
    c["num_layers"] = num_layers;
    c["bidirectional"] = bidirectional;
    if (cell == Cell::RNNTanh || cell == Cell::RNNReLU) c["nonlinearity"] = cell == Cell::RNNTanh ? "tanh" : "relu";
    return c;
}

// ============================================================================ LastStep

Shape LastStep::output_shape(const Shape& in) const {
    if (in.size() != 3) throw std::invalid_argument("last_step: expects [batch, time, features], input is " + shape_str(in));
    return {in[0], in[2]};
}

void LastStep::forward(const Tensor& x, Tensor& y, bool) {
    if (x.ndim() != 3 || x.dim(1) < 1)
        throw std::invalid_argument("last_step: expects [batch, time >= 1, features], got " + shape_str(x.shape()));
    const int64_t N = x.dim(0), T = x.dim(1), F = x.dim(2);
    y.resize({N, F});
    for (int64_t n = 0; n < N; ++n) std::copy(x.data() + (n * T + T - 1) * F, x.data() + (n * T + T) * F, y.data() + n * F);
}

void LastStep::backward(const Tensor&, Tensor&) { inference_only(type()); }

}  // namespace nn
