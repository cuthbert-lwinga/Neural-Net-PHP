#include "neuralnet/transformer.h"

#include "neuralnet/ops.h"
#include "neuralnet/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace nn {

namespace {

// y[r] = LayerNorm(x[r] (+ residual[r])) over rows of width D.
void layer_norm_rows(float* x, const float* residual, int64_t rows, int64_t D, const Tensor& w, const Tensor& b, double eps) {
    ThreadPool::global().parallel_for(rows, std::max<int64_t>(1, 16384 / D), [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            float* v = x + r * D;
            if (residual)
                for (int64_t i = 0; i < D; ++i) v[i] += residual[r * D + i];
            double mean = 0.0, var = 0.0;
            for (int64_t i = 0; i < D; ++i) mean += v[i];
            mean /= static_cast<double>(D);
            for (int64_t i = 0; i < D; ++i) var += (v[i] - mean) * (v[i] - mean);
            var /= static_cast<double>(D);
            const float inv = static_cast<float>(1.0 / std::sqrt(var + eps)), m = static_cast<float>(mean);
            for (int64_t i = 0; i < D; ++i) v[i] = (v[i] - m) * inv * w[i] + b[i];
        }
    });
}

// out [rows, out] = in [rows, in] . W^T + b, W in PyTorch layout [out, in].
void linear(const float* in, int64_t rows, int64_t n_in, const Tensor& W, const Tensor& b, std::vector<float>& out) {
    const int64_t n_out = W.dim(0);
    out.resize(static_cast<size_t>(rows * n_out));
    ops::gemm(in, W.data(), out.data(), rows, n_out, n_in, false, true, false);
    float* o = out.data();
    ThreadPool::global().parallel_for(rows, std::max<int64_t>(1, 16384 / n_out), [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r)
            for (int64_t j = 0; j < n_out; ++j) o[r * n_out + j] += b[j];
    });
}

float activate(const std::string& kind, float x) {
    if (kind == "relu") return x > 0 ? x : 0.0f;
    if (kind == "gelu_tanh") return 0.5f * x * (1.0f + std::tanh(0.79788456080286536f * (x + 0.044715f * x * x * x)));
    return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752f));
}

}  // namespace

BertConfig Bert::config_from_json(const json::Value& e) {
    BertConfig c;
    c.vocab_size = e.at("vocab_size").as_int();
    c.hidden = e.at("hidden_size").as_int();
    c.layers = e.at("num_layers").as_int();
    c.heads = e.at("num_heads").as_int();
    c.intermediate = e.at("intermediate_size").as_int();
    c.max_positions = static_cast<int64_t>(e.get_number("max_positions", 512));
    c.type_vocab = static_cast<int64_t>(e.get_number("type_vocab_size", 2));
    c.eps = e.get_number("layer_norm_eps", 1e-12);
    c.activation = e.get_string("activation", "gelu");
    c.pad_id = static_cast<int64_t>(e.get_number("pad_id", 0));
    c.pooling = e.get_string("pooling", "none");
    c.normalize = e.get_bool("normalize", false);
    return c;
}

Bert::Bert(BertConfig c) : cfg(std::move(c)) {
    if (cfg.vocab_size < 1 || cfg.hidden < 1 || cfg.layers < 1 || cfg.heads < 1 || cfg.intermediate < 1 || cfg.max_positions < 1)
        throw std::invalid_argument("bert: sizes must be >= 1");
    if (cfg.hidden % cfg.heads) throw std::invalid_argument("bert: hidden size must divide evenly into heads");
    if (cfg.pooling != "none" && cfg.pooling != "cls" && cfg.pooling != "mean") throw std::invalid_argument("bert: pooling must be none, cls or mean");
    if (cfg.activation != "gelu" && cfg.activation != "gelu_tanh" && cfg.activation != "relu")
        throw std::invalid_argument("bert: activation must be gelu, gelu_tanh or relu");
    const int64_t H = cfg.hidden, I = cfg.intermediate;
    word_embeddings = Tensor({cfg.vocab_size, H});
    position_embeddings = Tensor({cfg.max_positions, H});
    if (cfg.type_vocab > 0) token_type_embeddings = Tensor({cfg.type_vocab, H});
    emb_ln_weight = Tensor({H}, 1.0f);
    emb_ln_bias = Tensor({H});
    blocks.resize(static_cast<size_t>(cfg.layers));
    for (Block& b : blocks) {
        for (Tensor* w : {&b.q_weight, &b.k_weight, &b.v_weight, &b.o_weight}) *w = Tensor({H, H});
        for (Tensor* v : {&b.q_bias, &b.k_bias, &b.v_bias, &b.o_bias, &b.ln1_bias, &b.ln2_bias, &b.ffn2_bias}) *v = Tensor({H});
        b.ln1_weight = Tensor({H}, 1.0f);
        b.ln2_weight = Tensor({H}, 1.0f);
        b.ffn1_weight = Tensor({I, H});
        b.ffn1_bias = Tensor({I});
        b.ffn2_weight = Tensor({H, I});
    }
}

Shape Bert::output_shape(const Shape& in) const {
    if (in.size() != 2) throw std::invalid_argument("bert: expects token ids [batch, tokens], input is " + shape_str(in));
    if (cfg.pooling == "none") return {in[0], in[1], cfg.hidden};
    return {in[0], cfg.hidden};
}

void Bert::forward(const Tensor& ids, Tensor& y, bool) {
    if (ids.ndim() != 2) throw std::invalid_argument("bert: expects token ids [batch, tokens], got " + shape_str(ids.shape()));
    const int64_t N = ids.dim(0), T = ids.dim(1), H = cfg.hidden, NH = cfg.heads, dh = H / NH, rows = N * T;
    if (T > cfg.max_positions) throw std::invalid_argument("bert: " + std::to_string(T) + " tokens is more than the model's " + std::to_string(cfg.max_positions));
    if (T < 1) throw std::invalid_argument("bert: no tokens");

    // Embeddings: word + position + token type 0, then LayerNorm. Padding mask from the pad id.
    std::vector<float> x(static_cast<size_t>(rows * H));
    std::vector<char> real(static_cast<size_t>(rows));
    for (int64_t n = 0; n < N; ++n)
        for (int64_t t = 0; t < T; ++t) {
            const float v = ids[n * T + t];
            const int64_t id = static_cast<int64_t>(v);
            if (!(v >= 0.0f) || static_cast<float>(id) != v || id >= cfg.vocab_size)
                throw std::invalid_argument("bert: " + std::to_string(v) + " is not a token id in [0, " + std::to_string(cfg.vocab_size) + ")");
            real[static_cast<size_t>(n * T + t)] = id != cfg.pad_id;
            float* row = x.data() + (n * T + t) * H;
            const float* we = word_embeddings.data() + id * H;
            const float* pe = position_embeddings.data() + t * H;
            for (int64_t i = 0; i < H; ++i) row[i] = we[i] + pe[i] + (cfg.type_vocab > 0 ? token_type_embeddings[i] : 0.0f);
        }
    layer_norm_rows(x.data(), nullptr, rows, H, emb_ln_weight, emb_ln_bias, cfg.eps);

    std::vector<float> q, k, v, ctx(static_cast<size_t>(rows * H)), attn, h1, h2;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    using Stride = Eigen::OuterStride<>;
    using CMap = Eigen::Map<const MatRM, Eigen::Unaligned, Stride>;
    using Map = Eigen::Map<MatRM, Eigen::Unaligned, Stride>;
    for (const Block& b : blocks) {
        linear(x.data(), rows, H, b.q_weight, b.q_bias, q);
        linear(x.data(), rows, H, b.k_weight, b.k_bias, k);
        linear(x.data(), rows, H, b.v_weight, b.v_bias, v);
        // One (sample, head) per task: softmax(Q K^T / sqrt(d) + mask) V
        ThreadPool::global().parallel_for(N * NH, 1, [&](int64_t a, int64_t e) {
            MatRM scores(T, T);
            for (int64_t task = a; task < e; ++task) {
                const int64_t n = task / NH, hd = task % NH;
                const int64_t off = n * T * H + hd * dh;
                CMap Q(q.data() + off, T, dh, Stride(H)), K(k.data() + off, T, dh, Stride(H)), V(v.data() + off, T, dh, Stride(H));
                scores.noalias() = (Q * K.transpose()) * scale;
                for (int64_t i = 0; i < T; ++i) {
                    auto row = scores.row(i).array();
                    for (int64_t j = 0; j < T; ++j)
                        if (!real[static_cast<size_t>(n * T + j)]) row(j) = std::numeric_limits<float>::lowest();
                    const float mx = row.maxCoeff();
                    row = (row - mx).exp();
                    row /= row.sum();
                }
                Map C(ctx.data() + off, T, dh, Stride(H));
                C.noalias() = scores * V;
            }
        });
        linear(ctx.data(), rows, H, b.o_weight, b.o_bias, attn);
        layer_norm_rows(attn.data(), x.data(), rows, H, b.ln1_weight, b.ln1_bias, cfg.eps);   // x = LN(x + attn)
        x.swap(attn);
        linear(x.data(), rows, H, b.ffn1_weight, b.ffn1_bias, h1);
        const std::string act = cfg.activation;
        float* hp = h1.data();
        ops::parallel_elements(static_cast<int64_t>(h1.size()), [&](int64_t s, int64_t e2) {
            for (int64_t i = s; i < e2; ++i) hp[i] = activate(act, hp[i]);
        });
        linear(h1.data(), rows, cfg.intermediate, b.ffn2_weight, b.ffn2_bias, h2);
        layer_norm_rows(h2.data(), x.data(), rows, H, b.ln2_weight, b.ln2_bias, cfg.eps);   // x = LN(x + ffn)
        x.swap(h2);
    }

    if (cfg.pooling == "none") {
        y = Tensor({N, T, H}, std::move(x));
        return;
    }
    y.resize({N, H});
    for (int64_t n = 0; n < N; ++n) {
        float* out = y.data() + n * H;
        if (cfg.pooling == "cls") {
            std::copy(x.data() + n * T * H, x.data() + n * T * H + H, out);
        } else {
            std::vector<double> sum(static_cast<size_t>(H), 0.0);
            int64_t count = 0;
            for (int64_t t = 0; t < T; ++t) {
                if (!real[static_cast<size_t>(n * T + t)]) continue;
                ++count;
                for (int64_t i = 0; i < H; ++i) sum[static_cast<size_t>(i)] += x[static_cast<size_t>((n * T + t) * H + i)];
            }
            const double d = std::max<double>(static_cast<double>(count), 1e-9);
            for (int64_t i = 0; i < H; ++i) out[i] = static_cast<float>(sum[static_cast<size_t>(i)] / d);
        }
        if (cfg.normalize) {
            double norm = 0.0;
            for (int64_t i = 0; i < H; ++i) norm += static_cast<double>(out[i]) * out[i];
            const float inv = static_cast<float>(1.0 / std::max(std::sqrt(norm), 1e-12));
            for (int64_t i = 0; i < H; ++i) out[i] *= inv;
        }
    }
}

void Bert::backward(const Tensor&, Tensor&) {
    throw std::logic_error("bert: training in C++ isn't supported; fine-tune in PyTorch and export");
}

std::vector<Param> Bert::params() {
    std::vector<Param> p{{"word_embeddings", &word_embeddings, nullptr}, {"position_embeddings", &position_embeddings, nullptr}};
    if (cfg.type_vocab > 0) p.push_back({"token_type_embeddings", &token_type_embeddings, nullptr});
    p.push_back({"emb_ln_weight", &emb_ln_weight, nullptr});
    p.push_back({"emb_ln_bias", &emb_ln_bias, nullptr});
    for (size_t i = 0; i < blocks.size(); ++i) {
        Block& b = blocks[i];
        const std::string s = "l" + std::to_string(i) + ".";
        const std::pair<const char*, Tensor*> items[] = {
            {"q_weight", &b.q_weight}, {"q_bias", &b.q_bias}, {"k_weight", &b.k_weight}, {"k_bias", &b.k_bias},
            {"v_weight", &b.v_weight}, {"v_bias", &b.v_bias}, {"o_weight", &b.o_weight}, {"o_bias", &b.o_bias},
            {"ln1_weight", &b.ln1_weight}, {"ln1_bias", &b.ln1_bias}, {"ffn1_weight", &b.ffn1_weight}, {"ffn1_bias", &b.ffn1_bias},
            {"ffn2_weight", &b.ffn2_weight}, {"ffn2_bias", &b.ffn2_bias}, {"ln2_weight", &b.ln2_weight}, {"ln2_bias", &b.ln2_bias},
        };
        for (const auto& [key, t] : items) p.push_back({s + key, t, nullptr});
    }
    return p;
}

json::Value Bert::config() const {
    json::Value c = json::Value::object();
    c["vocab_size"] = cfg.vocab_size;
    c["hidden_size"] = cfg.hidden;
    c["num_layers"] = cfg.layers;
    c["num_heads"] = cfg.heads;
    c["intermediate_size"] = cfg.intermediate;
    c["max_positions"] = cfg.max_positions;
    c["type_vocab_size"] = cfg.type_vocab;
    c["layer_norm_eps"] = cfg.eps;
    c["activation"] = cfg.activation;
    c["pad_id"] = cfg.pad_id;
    c["pooling"] = cfg.pooling;
    c["normalize"] = cfg.normalize;
    return c;
}

}  // namespace nn
