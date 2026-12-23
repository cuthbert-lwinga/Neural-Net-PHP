// neuralnet test suite. No framework: each TEST registers itself; failures print and set the exit code.
#include "neuralnet/neuralnet.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <thread>
#include <random>
#include <string>
#include <vector>

using namespace nn;

namespace {

struct TestCase { const char* name; std::function<void()> fn; };
std::vector<TestCase>& registry() { static std::vector<TestCase> r; return r; }
int g_failures = 0;
const char* g_current = "";

struct Register { Register(const char* n, std::function<void()> f) { registry().push_back({n, std::move(f)}); } };
#define TEST(name) static void name(); static Register reg_##name(#name, name); static void name()

#define CHECK(cond) do { if (!(cond)) { std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_failures; } } while (0)
#define CHECK_NEAR(a, b, tol) do { double _a = (a), _b = (b); if (!(std::fabs(_a - _b) <= (tol))) { \
    std::printf("  FAIL %s:%d: %s = %.8g, %s = %.8g (tol %.3g)\n", __FILE__, __LINE__, #a, _a, #b, _b, (double)(tol)); ++g_failures; } } while (0)
#define CHECK_THROWS(expr) do { bool _t = false; try { expr; } catch (const std::exception&) { _t = true; } \
    if (!_t) { std::printf("  FAIL %s:%d: expected an exception from %s\n", __FILE__, __LINE__, #expr); ++g_failures; } } while (0)

Tensor random_tensor(Shape s, float lo = -1.0f, float hi = 1.0f) {
    Tensor t(std::move(s));
    std::uniform_real_distribution<float> d(lo, hi);
    for (int64_t i = 0; i < t.size(); ++i) t[i] = d(rng());
    return t;
}

std::string tmp_path(const std::string& name) { return "build/test_" + name; }

// ---------------------------------------------------------------- gradient checking helpers

// f(x) = sum(layer(x) * r) + reg. Compares layer.backward with central differences, for the
// input and for every parameter.
void grad_check_layer(Layer& layer, Tensor x, double tol = 2e-2, float away_from_zero = 0.0f) {
    if (away_from_zero > 0) {
        for (int64_t i = 0; i < x.size(); ++i)
            if (std::fabs(x[i]) < away_from_zero) x[i] = x[i] < 0 ? -away_from_zero : away_from_zero;
    }
    Tensor y;
    layer.forward(x, y, true);
    Tensor r = random_tensor(y.shape());

    auto objective = [&](const Tensor& in) {
        Tensor out;
        layer.forward(in, out, false);
        double s = 0.0;
        for (int64_t i = 0; i < out.size(); ++i) s += static_cast<double>(out[i]) * r[i];
        return s + layer.regularization_loss();
    };

    layer.forward(x, y, true);
    Tensor dx;
    layer.backward(r, dx);
    std::vector<Param> params = layer.params();
    std::vector<Tensor> analytic;
    for (const Param& p : params) analytic.push_back(*p.grad);

    const float eps = 1e-2f;
    auto compare = [&](const char* what, float& slot, double analytic_value, const Tensor& in) {
        const float keep = slot;
        slot = keep + eps; double up = objective(in);
        slot = keep - eps; double down = objective(in);
        slot = keep;
        double numeric = (up - down) / (2.0 * eps);
        double err = std::fabs(numeric - analytic_value) / std::max(1.0, std::fabs(numeric));
        if (err > tol) {
            std::printf("  FAIL %s %s grad: analytic %.6g numeric %.6g\n", layer.type().c_str(), what, analytic_value, numeric);
            ++g_failures;
            return false;
        }
        return true;
    };
    Tensor xin = x;
    for (int64_t i = 0; i < xin.size(); ++i)
        if (!compare("input", xin[i], dx[i], xin)) break;
    for (size_t k = 0; k < params.size(); ++k) {
        Tensor& v = *params[k].value;
        for (int64_t i = 0; i < v.size(); ++i)
            if (!compare(params[k].name.c_str(), v[i], analytic[k][i], xin)) break;
    }
}

void grad_check_loss(const Loss& loss, Tensor pred, const Tensor& target, double tol = 2e-2) {
    Tensor grad;
    loss.compute(pred, target, &grad);
    const float eps = 1e-3f;
    for (int64_t i = 0; i < pred.size(); ++i) {
        const float keep = pred[i];
        pred[i] = keep + eps; double up = loss.compute(pred, target, nullptr);
        pred[i] = keep - eps; double down = loss.compute(pred, target, nullptr);
        pred[i] = keep;
        double numeric = (up - down) / (2.0 * eps);
        if (std::fabs(numeric - grad[i]) / std::max(1.0, std::fabs(numeric)) > tol) {
            std::printf("  FAIL %s grad[%lld]: analytic %.6g numeric %.6g\n", loss.type().c_str(), static_cast<long long>(i), grad[i], numeric);
            ++g_failures;
            return;
        }
    }
}

}  // namespace

// ================================================================ basics

TEST(json_round_trip) {
    json::Value v = json::Value::parse(R"({"a": [1, 2.5, -3e2, true, null], "s": "q\"\\\n\u00e9\ud83d\ude00", "o": {}})");
    CHECK(v.at("a")[0].as_int() == 1);
    CHECK_NEAR(v.at("a")[2].as_number(), -300.0, 0);
    CHECK(v.at("a")[3].as_bool());
    CHECK(v.at("a")[4].is_null());
    CHECK(v.at("s").as_string() == "q\"\\\n\xc3\xa9\xf0\x9f\x98\x80");
    json::Value again = json::Value::parse(v.dump());
    CHECK(again.dump() == v.dump());
    CHECK(json::Value::parse(v.dump(2)).dump() == v.dump());
    CHECK_THROWS(json::Value::parse("{\"a\":1,}"));
    CHECK_THROWS(json::Value::parse("{\"a\":1,\"a\":2}"));
    CHECK_THROWS(json::Value::parse(std::string(200, '[')));   // depth limit
    CHECK_THROWS(json::Value::parse("[1] x"));
    CHECK_THROWS(json::Value::parse("\"\\ud800\""));
}

TEST(crc32_matches_zlib) {
    const char* s = "123456789";
    CHECK(crc32(s, 9) == 0xCBF43926u);
    CHECK(crc32(nullptr, 0) == 0u);
}

TEST(tensor_basics) {
    Tensor t({2, 3, 4}, 1.5f);
    CHECK(t.size() == 24 && t.rows() == 2 && t.cols() == 12 && t.dim(-1) == 4);
    t.reshape({6, 4});
    CHECK(t.rows() == 6);
    CHECK_THROWS(t.reshape({5, 5}));
    CHECK_THROWS(Tensor({2, 2}, std::vector<float>{1, 2, 3}));
    Tensor a({4, 2}, std::vector<float>{0, 1, 2, 3, 4, 5, 6, 7});
    Tensor s = a.slice_rows(1, 2);
    CHECK(s.rows() == 2 && s[0] == 2 && s[3] == 5);
    int64_t idx[] = {3, 0};
    Tensor g;
    g.gather_rows(a, idx, 2);
    CHECK(g[0] == 6 && g[1] == 7 && g[2] == 0);
    int64_t bad[] = {9};
    CHECK_THROWS(g.gather_rows(a, bad, 1));
}

TEST(thread_pool_covers_every_index_once) {
    ThreadPool pool(3);
    std::vector<std::atomic<int>> hits(10007);
    pool.parallel_for(10007, 7, [&](int64_t a, int64_t b) { for (int64_t i = a; i < b; ++i) hits[i]++; });
    bool ok = true;
    for (auto& h : hits) ok &= (h.load() == 1);
    CHECK(ok);
    // nested calls run inline instead of deadlocking
    std::atomic<int64_t> total{0};
    pool.parallel_for(8, 1, [&](int64_t a, int64_t b) {
        for (int64_t i = a; i < b; ++i) pool.parallel_for(100, 1, [&](int64_t c, int64_t d) { total += d - c; });
    });
    CHECK(total.load() == 800);
    CHECK_THROWS(pool.parallel_for(100, 1, [&](int64_t a, int64_t) { if (a > 0) throw std::runtime_error("boom"); }));
}

TEST(gemm_matches_naive_all_layouts) {
    for (size_t threads : {1, 4}) {
        ThreadPool::set_global_threads(threads);
        const int64_t sizes[][3] = {{1, 1, 1}, {3, 5, 7}, {1, 512, 1024}, {300, 200, 150}, {2, 3000, 64}, {700, 3, 90}};
        for (auto& sz : sizes) {
            const int64_t M = sz[0], N = sz[1], K = sz[2];
            for (int ta = 0; ta < 2; ++ta) for (int tb = 0; tb < 2; ++tb) for (int acc = 0; acc < 2; ++acc) {
                Tensor A = random_tensor(ta ? Shape{K, M} : Shape{M, K});
                Tensor B = random_tensor(tb ? Shape{N, K} : Shape{K, N});
                Tensor C = random_tensor({M, N});
                Tensor C0 = C;
                ops::gemm(A.data(), B.data(), C.data(), M, N, K, ta, tb, acc);
                double worst = 0.0;
                for (int64_t i = 0; i < M; i += std::max<int64_t>(1, M / 7))
                    for (int64_t j = 0; j < N; j += std::max<int64_t>(1, N / 7)) {
                        double ref = acc ? C0.at(i, j) : 0.0;
                        for (int64_t k = 0; k < K; ++k)
                            ref += static_cast<double>(ta ? A.at(k, i) : A.at(i, k)) * (tb ? B.at(j, k) : B.at(k, j));
                        worst = std::max(worst, std::fabs(ref - C.at(i, j)));
                    }
                if (worst > 1e-3 * std::sqrt(static_cast<double>(K))) {
                    std::printf("  FAIL gemm M=%lld N=%lld K=%lld ta=%d tb=%d acc=%d threads=%zu err=%g\n", (long long)M, (long long)N,
                                (long long)K, ta, tb, acc, threads, worst);
                    ++g_failures;
                }
            }
        }
    }
    ThreadPool::set_global_threads(std::thread::hardware_concurrency());
}

// ================================================================ gradients

TEST(gradients_dense) {
    Dense d(5, 4);
    grad_check_layer(d, random_tensor({3, 5}));
    Dense r(4, 3, DenseRegularization{0.01, 0.02, 0.03, 0.04});
    r.bias = random_tensor({3});
    grad_check_layer(r, random_tensor({2, 4}));
    Dense seq(4, 2);     // works on the last dimension: [2, 3, 4] -> [2, 3, 2]
    grad_check_layer(seq, random_tensor({2, 3, 4}));
}

TEST(gradients_activations) {
    ReLU relu;           grad_check_layer(relu, random_tensor({4, 6}), 2e-2, 0.05f);
    LeakyReLU leaky(0.1f); grad_check_layer(leaky, random_tensor({4, 6}), 2e-2, 0.05f);
    Sigmoid sig;         grad_check_layer(sig, random_tensor({4, 6}, -3, 3));
    Tanh th;             grad_check_layer(th, random_tensor({4, 6}, -2, 2));
    Softmax sm;          grad_check_layer(sm, random_tensor({4, 6}, -2, 2));
    Softmax sm3;         grad_check_layer(sm3, random_tensor({2, 3, 4}, -2, 2));
    for (const char* name : {"relu6", "silu", "gelu", "gelu_tanh", "hardsigmoid", "hardswish"}) {
        Activation a(Activation::parse(name));
        Tensor x = random_tensor({4, 8}, -7, 7);
        for (int64_t i = 0; i < x.size(); ++i)   // keep clear of the kinks at -3, 0, 3, 6
            for (float kink : {-3.0f, 0.0f, 3.0f, 6.0f})
                if (std::fabs(x[i] - kink) < 0.05f) x[i] = kink + 0.1f;
        grad_check_layer(a, x);
    }
    Linear lin;          grad_check_layer(lin, random_tensor({3, 3}));
    Flatten fl;          grad_check_layer(fl, random_tensor({2, 3, 2}));
}

TEST(gradients_losses) {
    Tensor probs({4, 3});
    Softmax sm;
    sm.forward(random_tensor({4, 3}, -1, 1), probs, false);
    Tensor ids({4}, std::vector<float>{0, 2, 1, 2});
    Tensor onehot({4, 3}, std::vector<float>{1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1});
    grad_check_loss(CategoricalCrossentropy(), probs, ids);
    grad_check_loss(CategoricalCrossentropy(), probs, onehot);
    CHECK_NEAR(CategoricalCrossentropy().compute(probs, ids, nullptr), CategoricalCrossentropy().compute(probs, onehot, nullptr), 1e-6);

    Tensor p = random_tensor({5, 2}, 0.1f, 0.9f);
    Tensor t({5, 2}, std::vector<float>{0, 1, 1, 0, 1, 1, 0, 0, 1, 0});
    grad_check_loss(BinaryCrossentropy(), p, t);
    Tensor a = random_tensor({5, 3}), b = random_tensor({5, 3});
    grad_check_loss(MeanSquaredError(), a, b);
    for (int64_t i = 0; i < a.size(); ++i) if (std::fabs(a[i] - b[i]) < 0.05f) a[i] = b[i] + 0.1f;
    grad_check_loss(MeanAbsoluteError(), a, b);
}

TEST(softmax_crossentropy_shortcut_equals_full_chain) {
    Tensor logits = random_tensor({6, 4}, -2, 2);
    Tensor ids({6}, std::vector<float>{0, 1, 2, 3, 1, 0});
    Softmax sm;
    Tensor probs, d_probs, full, shortcut;
    sm.forward(logits, probs, true);
    CategoricalCrossentropy cce;
    cce.compute(probs, ids, &d_probs);
    sm.backward(d_probs, full);
    cce.softmax_gradient(probs, ids, shortcut);
    double worst = 0.0;
    for (int64_t i = 0; i < full.size(); ++i) worst = std::max(worst, (double)std::fabs(full[i] - shortcut[i]));
    CHECK(worst < 1e-5);
}

TEST(dropout_train_vs_inference) {
    set_seed(7);
    Dropout d(0.3f);
    Tensor x({200, 100}, 1.0f), y, dx;
    d.forward(x, y, false);
    CHECK(y.values() == x.values());                     // inference: unchanged
    d.forward(x, y, true);
    int64_t zeros = (y.arr() == 0.0f).count();
    CHECK_NEAR(static_cast<double>(zeros) / y.size(), 0.3, 0.02);
    CHECK_NEAR(y.arr().mean(), 1.0, 0.03);               // scaled so the mean is kept
    Tensor g({200, 100}, 1.0f);
    d.backward(g, dx);
    CHECK(dx.values() == y.values());                    // same mask on the way back
    CHECK_THROWS(Dropout(1.0f));
}

// ================================================================ training

TEST(train_spiral_classifier) {
    set_seed(1);
    auto [X, y] = data::spiral(3000, 3);
    auto [Xv, yv] = data::spiral(900, 3);
    Model m;
    m.add<Dense>(2, 128, DenseRegularization{0, 5e-5, 0, 5e-5});
    m.add<ReLU>();
    m.add<Dense>(128, 128);
    m.add<ReLU>();
    m.add<Dense>(128, 3);
    m.add<Softmax>();
    m.set_input_shape({-1, 2});
    m.set(std::make_unique<CategoricalCrossentropy>(), std::make_unique<Adam>(0.005, 1e-4), std::make_unique<CategoricalAccuracy>());
    TrainOptions o;
    o.epochs = 150; o.batch_size = 64; o.verbose = false; o.val_x = &Xv; o.val_y = &yv;
    auto hist = m.train(X, y, o);
    std::printf("  spiral: train acc %.3f, val acc %.3f, %.2fs/epoch\n", hist.back().train.accuracy, hist.back().validation.accuracy,
                hist.back().seconds);
    CHECK(hist.back().validation.accuracy > 0.85);   // this noisy spiral overlaps; ~0.9 is its ceiling
    CHECK(hist.back().train.regularization_loss > 0.0);   // regularization is really applied now
}

TEST(train_sine_regression) {
    set_seed(2);
    auto [X, y] = data::sine(1000);
    Model m;
    m.add<Dense>(1, 64); m.add<Tanh>();
    m.add<Dense>(64, 64); m.add<Tanh>();
    m.add<Dense>(64, 1); m.add<Linear>();
    m.set(std::make_unique<MeanSquaredError>(), std::make_unique<Adam>(0.005, 1e-3), std::make_unique<RegressionAccuracy>());
    TrainOptions o;
    o.epochs = 200; o.batch_size = 32; o.verbose = false;
    auto hist = m.train(X, y, o);
    std::printf("  sine: mse %.5f\n", hist.back().train.data_loss);
    CHECK(hist.back().train.data_loss < 0.005);
}

TEST(train_binary_with_sigmoid) {
    set_seed(3);
    auto [X, ids] = data::spiral(1000, 2);
    Tensor y({X.rows(), 1});
    for (int64_t i = 0; i < y.size(); ++i) y[i] = ids[i];
    Model m;
    m.add<Dense>(2, 64); m.add<ReLU>();
    m.add<Dense>(64, 64); m.add<ReLU>();
    m.add<Dense>(64, 1); m.add<Sigmoid>();
    m.set(std::make_unique<BinaryCrossentropy>(), std::make_unique<Adam>(0.01), std::make_unique<BinaryAccuracy>());
    TrainOptions o;
    o.epochs = 80; o.batch_size = 32; o.verbose = false;
    auto hist = m.train(X, y, o);
    std::printf("  binary: acc %.3f\n", hist.back().train.accuracy);
    CHECK(hist.back().train.accuracy > 0.9);
}

TEST(every_optimizer_learns) {
    auto [X, y] = data::spiral(600, 3);
    struct Case { const char* name; std::function<std::unique_ptr<Optimizer>()> make; };
    std::vector<Case> cases = {
        {"sgd", [] { return std::make_unique<SGD>(1.0, 1e-3); }},
        {"sgd+momentum", [] { return std::make_unique<SGD>(0.1, 1e-3, 0.9); }},
        {"adagrad", [] { return std::make_unique<Adagrad>(0.5, 1e-4); }},
        {"rmsprop", [] { return std::make_unique<RMSprop>(0.02, 1e-4); }},
        {"adam", [] { return std::make_unique<Adam>(0.01, 1e-4); }},
    };
    for (auto& c : cases) {
        set_seed(4);
        Model m;
        m.add<Dense>(2, 64); m.add<ReLU>(); m.add<Dense>(64, 3); m.add<Softmax>();
        m.set(std::make_unique<CategoricalCrossentropy>(), c.make(), std::make_unique<CategoricalAccuracy>());
        double before = m.evaluate(X, y).data_loss;
        TrainOptions o;
        o.epochs = 100; o.batch_size = 32; o.verbose = false;
        double after = m.train(X, y, o).back().train.data_loss;
        if (!(after < 0.8 * before)) {
            std::printf("  FAIL %s: loss %.4f -> %.4f\n", c.name, before, after);
            ++g_failures;
        }
    }
}

// ================================================================ files

TEST(save_load_gives_identical_predictions) {
    set_seed(5);
    Model m;
    m.add<Dense>(6, 8, DenseRegularization{0.001, 0.002, 0, 0}).name = "hidden";
    m.add<LeakyReLU>(0.2f);
    m.add<Dropout>(0.25f);
    m.add<Dense>(8, 4);
    m.add<Tanh>();
    m.add<Dense>(4, 3);
    m.add<Softmax>();
    m.set_input_shape({-1, 6});
    m.metadata["note"] = "unit test";
    const std::string path = tmp_path("roundtrip.nnp");
    m.save(path);
    Model l = Model::load(path);
    Tensor X = random_tensor({10, 6});
    Tensor a = m.predict(X), b = l.predict(X);
    CHECK(a.values() == b.values());
    CHECK(l.size() == m.size());
    CHECK(l.layer(0).name == "hidden");
    CHECK(dynamic_cast<Dense&>(l.layer(0)).reg.weight_l2 == 0.002);
    CHECK(dynamic_cast<Dropout&>(l.layer(2)).rate == 0.25f);
    CHECK(l.input_shape() == (Shape{-1, 6}));
    CHECK(l.metadata.at("note").as_string() == "unit test");
    // Saving twice gives the same bytes.
    l.save(path + "2");
    std::ifstream f1(path, std::ios::binary), f2(path + "2", std::ios::binary);
    std::string s1((std::istreambuf_iterator<char>(f1)), {}), s2((std::istreambuf_iterator<char>(f2)), {});
    CHECK(s1 == s2);
}

TEST(damaged_files_are_rejected_cleanly) {
    Model m;
    m.add<Dense>(3, 2);
    m.add<Softmax>();
    const std::string path = tmp_path("damage.nnp");
    m.save(path);
    std::ifstream in(path, std::ios::binary);
    const std::string good((std::istreambuf_iterator<char>(in)), {});
    auto write = [&](const std::string& bytes) { std::ofstream(path, std::ios::binary | std::ios::trunc) << bytes; };

    write(good.substr(0, good.size() - 5));         CHECK_THROWS(Model::load(path));   // truncated
    std::string b = good; b[0] = 'X';  write(b);    CHECK_THROWS(Model::load(path));   // bad magic
    b = good; b[4] = 9; write(b);                   CHECK_THROWS(Model::load(path));   // future version
    b = good; b[b.size() - 1] ^= 0x55; write(b);    CHECK_THROWS(Model::load(path));   // checksum
    b = good; b[8] = '\xff'; b[9] = '\xff'; b[10] = '\xff'; write(b); CHECK_THROWS(Model::load(path)); // header length
    write("");                                      CHECK_THROWS(Model::load(path));
    CHECK_THROWS(Model::load(tmp_path("does-not-exist.nnp")));
}

TEST(shape_mismatches_are_explained) {
    Model m;
    m.add<Dense>(4, 3);
    m.add<Dense>(5, 2);   // wrong: previous layer outputs 3
    CHECK_THROWS(m.set_input_shape({-1, 4}));
    Model ok;
    ok.add<Dense>(4, 3);
    CHECK_THROWS(ok.predict(random_tensor({2, 5})));
}

// ================================================================ Phase 2: convolutional layers

namespace {

void randomize_params(Layer& l, float scale = 0.5f) {
    for (const Param& p : l.params()) *p.value = random_tensor(p.value->shape(), -scale, scale);
}

double max_diff(const Tensor& a, const std::vector<double>& b) {
    if (a.size() != static_cast<int64_t>(b.size())) return 1e9;
    double m = 0.0;
    for (int64_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[static_cast<size_t>(i)]));
    return m;
}

// Plain-loop convolution in double: the definition, no im2col.
std::vector<double> naive_conv(const Tensor& x, const Conv& c, int64_t OH, int64_t OW) {
    const int64_t N = x.dim(0), C = x.dim(1), H = c.dims == 2 ? x.dim(2) : 1, W = x.dim(-1);
    const int64_t Cout = c.out_channels(), Cin_g = C / c.groups, Cout_g = Cout / c.groups;
    const Window& w = c.window;
    std::vector<double> y(static_cast<size_t>(N * Cout * OH * OW));
    for (int64_t n = 0; n < N; ++n)
        for (int64_t oc = 0; oc < Cout; ++oc)
            for (int64_t oh = 0; oh < OH; ++oh)
                for (int64_t ow = 0; ow < OW; ++ow) {
                    double s = c.bias[oc];
                    for (int64_t icl = 0; icl < Cin_g; ++icl) {
                        const int64_t ic = (oc / Cout_g) * Cin_g + icl;
                        for (int64_t ki = 0; ki < w.kh; ++ki)
                            for (int64_t kj = 0; kj < w.kw; ++kj) {
                                const int64_t ih = oh * w.sh - w.ph + ki * w.dh, iw = ow * w.sw - w.pw + kj * w.dw;
                                if (ih < 0 || ih >= H || iw < 0 || iw >= W) continue;
                                s += static_cast<double>(c.weight[((oc * Cin_g + icl) * w.kh + ki) * w.kw + kj]) *
                                     x[((n * C + ic) * H + ih) * W + iw];
                            }
                    }
                    y[static_cast<size_t>(((n * Cout + oc) * OH + oh) * OW + ow)] = s;
                }
    return y;
}

}  // namespace

TEST(conv_matches_naive_all_settings) {
    struct Case { int dims; int64_t n, cin, h, w, cout, kh, kw, sh, sw, ph, pw, dh, dw, groups; };
    const Case cases[] = {
        {2, 2, 3, 9, 8, 4, 3, 3, 1, 1, 1, 1, 1, 1, 1},        // plain 3x3, same padding
        {2, 1, 4, 10, 7, 6, 3, 2, 2, 1, 0, 1, 1, 1, 2},       // grouped, uneven kernel/stride/padding
        {2, 3, 6, 8, 8, 6, 3, 3, 1, 1, 1, 1, 1, 1, 6},        // depthwise
        {2, 2, 6, 11, 9, 12, 3, 3, 2, 2, 2, 1, 2, 2, 6},      // depthwise x2 channels, strided, dilated
        {2, 9, 5, 6, 6, 7, 1, 1, 1, 1, 0, 0, 1, 1, 1},        // pointwise 1x1 (no im2col), many samples
        {2, 1, 2, 5, 5, 3, 5, 5, 1, 1, 2, 2, 1, 1, 1},        // kernel as big as the image
        {2, 16, 3, 12, 12, 8, 3, 3, 2, 2, 1, 1, 1, 1, 1},     // batch split across threads
        {1, 2, 3, 1, 20, 5, 1, 4, 1, 2, 0, 1, 1, 3, 1},       // conv1d: stride 2, padding 1, dilation 3
        {1, 3, 4, 1, 16, 4, 1, 3, 1, 1, 0, 1, 1, 1, 4},       // conv1d depthwise
    };
    for (size_t threads : {size_t(1), size_t(4)}) {
        ThreadPool::set_global_threads(threads);
        for (const Case& k : cases) {
            Window w{k.kh, k.kw, k.sh, k.sw, k.ph, k.pw, k.dh, k.dw};
            Conv c(k.dims, k.cin, k.cout, w, k.groups);
            randomize_params(c);
            Tensor x = random_tensor(k.dims == 2 ? Shape{k.n, k.cin, k.h, k.w} : Shape{k.n, k.cin, k.w});
            Tensor y;
            c.forward(x, y, false);
            const Shape expect = c.output_shape(x.shape());
            CHECK(y.shape() == expect);
            const int64_t OH = k.dims == 2 ? y.dim(2) : 1, OW = y.dim(-1);
            const double d = max_diff(y, naive_conv(x, c, OH, OW));
            if (d > 1e-4) {
                std::printf("  FAIL conv case cin=%lld groups=%lld threads=%zu: max diff %.3g\n", (long long)k.cin, (long long)k.groups, threads, d);
                ++g_failures;
            }
        }
    }
    ThreadPool::set_global_threads(std::thread::hardware_concurrency());
    // Output size, PyTorch's formula: floor((in + 2p - d(k-1) - 1) / s) + 1
    Conv c(2, 1, 1, Window{3, 3, 2, 2, 1, 1, 1, 1});
    CHECK(c.output_shape({-1, 1, 28, 28}) == (Shape{-1, 1, 14, 14}));
    CHECK(c.output_shape({-1, 1, -1, 9}) == (Shape{-1, 1, -1, 5}));
    CHECK_THROWS(c.output_shape({-1, 2, 28, 28}));
    CHECK_THROWS(Conv(2, 3, 4, Window{}, 2));   // 3 channels don't split into 2 groups
}

TEST(pooling_matches_definition) {
    // Sizes, checked against PyTorch by hand: 7 wide, kernel 2, stride 2 -> 3 (floor) or 4 (ceil_mode).
    Pool p(2, Pool::Mode::Max, Window{2, 2, 2, 2, 0, 0, 1, 1}, false);
    Pool pc(2, Pool::Mode::Max, Window{2, 2, 2, 2, 0, 0, 1, 1}, true);
    CHECK(p.output_shape({1, 1, 7, 7}) == (Shape{1, 1, 3, 3}));
    CHECK(pc.output_shape({1, 1, 7, 7}) == (Shape{1, 1, 4, 4}));
    // ceil_mode never starts a window in the right padding: 5 wide, k3 s2 p1 -> 3, not 4.
    Pool pp(1, Pool::Mode::Max, Window{1, 3, 1, 2, 0, 1, 1, 1}, true);
    CHECK(pp.output_shape({1, 1, 5}) == (Shape{1, 1, 3}));

    for (bool ceil_mode : {false, true})
        for (bool include_pad : {false, true}) {
            const Window w{3, 2, 2, 2, 1, 1, 1, 1};
            Pool mx(2, Pool::Mode::Max, w, ceil_mode), av(2, Pool::Mode::Avg, w, ceil_mode, include_pad);
            Tensor x = random_tensor({2, 3, 8, 7}, -2, 2);
            Tensor ym, ya;
            mx.forward(x, ym, false);
            av.forward(x, ya, false);
            const int64_t OH = ym.dim(2), OW = ym.dim(3), H = 8, W = 7;
            std::vector<double> rm, ra;
            for (int64_t pl = 0; pl < 6; ++pl)
                for (int64_t oh = 0; oh < OH; ++oh)
                    for (int64_t ow = 0; ow < OW; ++ow) {
                        double m = -1e30, s = 0;
                        int64_t inside = 0, in_padded = 0;
                        for (int64_t ki = 0; ki < w.kh; ++ki)
                            for (int64_t kj = 0; kj < w.kw; ++kj) {
                                const int64_t ih = oh * w.sh - w.ph + ki, iw = ow * w.sw - w.pw + kj;
                                // positions inside input + padding count when count_include_pad
                                if (ih < H + w.ph && iw < W + w.pw) ++in_padded;
                                if (ih < 0 || ih >= H || iw < 0 || iw >= W) continue;
                                const double v = x[(pl * H + ih) * W + iw];
                                m = std::max(m, v);
                                s += v;
                                ++inside;
                            }
                        rm.push_back(m);
                        ra.push_back(s / static_cast<double>(include_pad ? in_padded : inside));
                    }
            CHECK(max_diff(ym, rm) < 1e-6);
            CHECK(max_diff(ya, ra) < 1e-5);
        }

    // Adaptive: 7 -> 3 uses windows [0,3) [2,5) [4,7); output 1 is the global mean / max.
    AdaptivePool ad(1, Pool::Mode::Avg, 1, 3), gmax(2, Pool::Mode::Max, 1, 1), gavg(2, Pool::Mode::Avg, 1, 1);
    Tensor s({1, 1, 7}, std::vector<float>{1, 2, 3, 4, 5, 6, 7});
    Tensor y;
    ad.forward(s, y, false);
    CHECK(y.values() == (std::vector<float>{2, 4, 6}));
    Tensor img = random_tensor({2, 3, 5, 4});
    gmax.forward(img, y, false);
    CHECK(y.shape() == (Shape{2, 3, 1, 1}));
    CHECK(y[4] == img.values()[4 * 20 + 0] || y[4] >= *std::max_element(img.values().begin() + 80, img.values().begin() + 100));
    gavg.forward(img, y, false);
    double mean = 0;
    for (int i = 20; i < 40; ++i) mean += img[i];
    CHECK(std::fabs(y[1] - mean / 20) < 1e-6);
}

TEST(normalization_layers) {
    BatchNorm bn(3);
    bn.scale = Tensor({3}, std::vector<float>{1, 2, -1});
    bn.shift = Tensor({3}, std::vector<float>{0, 1, 0.5f});
    Tensor x = random_tensor({2, 3, 4});
    Tensor y;
    bn.forward(x, y, false);
    CHECK(std::fabs(y[4 + 1] - (x[4 + 1] * 2 + 1)) < 1e-6);        // sample 0, channel 1
    CHECK(std::fabs(y[12 + 8] - (-x[12 + 8] + 0.5f)) < 1e-6);      // sample 1, channel 2
    Tensor x2 = random_tensor({5, 3});                              // BatchNorm1d on [batch, features]
    bn.forward(x2, y, false);
    CHECK(std::fabs(y[3 * 3 + 2] - (-x2[3 * 3 + 2] + 0.5f)) < 1e-6);

    LayerNorm ln(6);
    Tensor z = random_tensor({2, 3, 6}, -3, 5);
    ln.forward(z, y, false);
    for (int64_t r = 0; r < 6; ++r) {
        double m = 0, v = 0;
        for (int i = 0; i < 6; ++i) m += y[r * 6 + i];
        for (int i = 0; i < 6; ++i) v += (y[r * 6 + i] - m / 6) * (y[r * 6 + i] - m / 6);
        CHECK(std::fabs(m / 6) < 1e-5 && std::fabs(v / 6 - 1) < 1e-3);
    }
}

// ================================================================ Phase 3: sequence layers

namespace {

// Plain-loop recurrent layer in double, written straight from PyTorch's documented equations.
std::vector<double> naive_recurrent(const Recurrent& r, const std::vector<double>& x, int64_t N, int64_t T) {
    const int64_t H = r.hidden_size, D = r.directions();
    std::vector<double> in = x;
    int64_t F = r.input_size;
    for (int64_t l = 0; l < r.num_layers; ++l) {
        std::vector<double> out(static_cast<size_t>(N * T * D * H));
        for (int64_t d = 0; d < D; ++d) {
            const size_t k = static_cast<size_t>(l * D + d);
            const Tensor &Wi = r.weight_ih[k], &Wh = r.weight_hh[k], &bi = r.bias_ih[k], &bh = r.bias_hh[k];
            auto gate = [&](int64_t row, const double* xt, const double* h) {   // returns (W_ih x + b_ih, W_hh h + b_hh) for one gate row
                double a = bi[row], b = bh[row];
                for (int64_t j = 0; j < F; ++j) a += Wi[row * F + j] * xt[j];
                for (int64_t j = 0; j < H; ++j) b += Wh[row * H + j] * h[j];
                return std::make_pair(a, b);
            };
            for (int64_t n = 0; n < N; ++n) {
                std::vector<double> h(static_cast<size_t>(H), 0.0), c(static_cast<size_t>(H), 0.0), nh(static_cast<size_t>(H));
                for (int64_t s = 0; s < T; ++s) {
                    const int64_t t = d == 0 ? s : T - 1 - s;
                    const double* xt = in.data() + (n * T + t) * F;
                    auto sig = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
                    for (int64_t j = 0; j < H; ++j) {
                        if (r.cell == Recurrent::Cell::LSTM) {
                            auto [ai, bi_] = gate(j, xt, h.data());
                            auto [af, bf] = gate(H + j, xt, h.data());
                            auto [ag, bg] = gate(2 * H + j, xt, h.data());
                            auto [ao, bo] = gate(3 * H + j, xt, h.data());
                            c[j] = sig(af + bf) * c[j] + sig(ai + bi_) * std::tanh(ag + bg);
                            nh[j] = sig(ao + bo) * std::tanh(c[j]);
                        } else if (r.cell == Recurrent::Cell::GRU) {
                            auto [ar, br] = gate(j, xt, h.data());
                            auto [az, bz] = gate(H + j, xt, h.data());
                            auto [an, bn] = gate(2 * H + j, xt, h.data());
                            const double rr = sig(ar + br), z = sig(az + bz), nn = std::tanh(an + rr * bn);
                            nh[j] = (1 - z) * nn + z * h[j];
                        } else {
                            auto [a, b] = gate(j, xt, h.data());
                            nh[j] = r.cell == Recurrent::Cell::RNNTanh ? std::tanh(a + b) : std::max(0.0, a + b);
                        }
                    }
                    h = nh;
                    for (int64_t j = 0; j < H; ++j) out[static_cast<size_t>((n * T + t) * D * H + d * H + j)] = h[j];
                }
            }
        }
        in = out;
        F = D * H;
    }
    return in;
}

}  // namespace

TEST(recurrent_layers_match_definition) {
    struct Case { Recurrent::Cell cell; int64_t in, hidden, layers; bool bidir; int64_t n, t; };
    const Case cases[] = {
        {Recurrent::Cell::LSTM, 5, 7, 1, false, 3, 6},
        {Recurrent::Cell::LSTM, 4, 6, 2, true, 2, 5},
        {Recurrent::Cell::GRU, 5, 8, 1, false, 4, 7},
        {Recurrent::Cell::GRU, 3, 5, 3, true, 2, 4},
        {Recurrent::Cell::RNNTanh, 4, 6, 2, false, 3, 5},
        {Recurrent::Cell::RNNReLU, 4, 6, 1, true, 2, 6},
        {Recurrent::Cell::LSTM, 16, 64, 1, false, 64, 3},   // big enough to use threads
    };
    for (size_t threads : {size_t(1), size_t(4)}) {
        ThreadPool::set_global_threads(threads);
        for (const Case& k : cases) {
            Recurrent r(k.cell, k.in, k.hidden, k.layers, k.bidir);
            randomize_params(r, 0.4f);
            Tensor x = random_tensor({k.n, k.t, k.in});
            Tensor y;
            r.forward(x, y, false);
            CHECK(y.shape() == (Shape{k.n, k.t, k.hidden * (k.bidir ? 2 : 1)}));
            const double d = max_diff(y, naive_recurrent(r, std::vector<double>(x.values().begin(), x.values().end()), k.n, k.t));
            if (d > 1e-5) {
                std::printf("  FAIL %s layers=%lld bidir=%d threads=%zu: max diff %.3g\n", r.type().c_str(), (long long)k.layers, k.bidir, threads, d);
                ++g_failures;
            }
        }
    }
    ThreadPool::set_global_threads(std::thread::hardware_concurrency());
    Recurrent r(Recurrent::Cell::GRU, 4, 3);
    CHECK(r.output_shape({-1, -1, 4}) == (Shape{-1, -1, 3}));
    CHECK_THROWS(r.output_shape({-1, 5, 3}));
}

TEST(embedding_and_last_step) {
    Embedding e(5, 3);
    randomize_params(e);
    Tensor ids({2, 2}, std::vector<float>{4, 0, 2, 2});
    Tensor y;
    e.forward(ids, y, false);
    CHECK(y.shape() == (Shape{2, 2, 3}));
    CHECK(y[0] == e.weight[12] && y[3] == e.weight[0] && y[9] == e.weight[6]);
    CHECK_THROWS(e.forward(Tensor({1, 1}, std::vector<float>{5}), y, false));      // out of range
    CHECK_THROWS(e.forward(Tensor({1, 1}, std::vector<float>{1.5f}), y, false));   // not a whole number
    CHECK_THROWS(e.forward(Tensor({1, 1}, std::vector<float>{-1}), y, false));

    LastStep last;
    Tensor seq({2, 3, 2}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    last.forward(seq, y, false);
    CHECK(y.values() == (std::vector<float>{5, 6, 11, 12}));
    CHECK(last.output_shape({-1, -1, 2}) == (Shape{-1, 2}));
}

TEST(cnn_and_rnn_models_save_load_and_refuse_training) {
    set_seed(9);
    Model cnn;
    cnn.add<Conv>(2, 3, 8, Window{3, 3, 1, 1, 1, 1, 1, 1});
    cnn.add<BatchNorm>(8);
    cnn.add<Activation>(Activation::Kind::ReLU6);
    cnn.add<Pool>(2, Pool::Mode::Max, Window{2, 2, 2, 2, 0, 0, 1, 1}, true);
    cnn.add<Conv>(2, 8, 8, Window{3, 3, 2, 2, 1, 1, 1, 1}, 8);
    cnn.add<Activation>(Activation::Kind::Hardswish);
    cnn.add<Pool>(2, Pool::Mode::Avg, Window{2, 2, 1, 1, 1, 1, 1, 1}, false, false);
    cnn.add<AdaptivePool>(2, Pool::Mode::Avg, 2, 2);
    cnn.add<Flatten>();
    cnn.add<Dense>(32, 4);
    cnn.add<Softmax>();
    cnn.set_input_shape({-1, 3, -1, -1});   // any image size

    Model rnn;
    rnn.add<Embedding>(50, 8);
    rnn.add<Recurrent>(Recurrent::Cell::LSTM, 8, 16, 2, true);
    rnn.add<LayerNorm>(32);
    rnn.add<Recurrent>(Recurrent::Cell::GRU, 32, 8);
    rnn.add<LastStep>();
    rnn.add<Dense>(8, 3);
    rnn.set_input_shape({-1, -1});           // any sequence length

    Tensor img = random_tensor({3, 3, 13, 11});
    Tensor tokens({2, 9});
    for (int64_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<float>((i * 7) % 50);

    for (Model* m : {&cnn, &rnn}) {
        for (size_t i = 0; i < m->size(); ++i) randomize_params(m->layer(i), 0.3f);
        const std::string path = tmp_path(m == &cnn ? "cnn.nnp" : "rnn.nnp");
        m->save(path);
        Model l = Model::load(path);
        const Tensor& x = m == &cnn ? img : tokens;
        Tensor a = m->predict(x), b = l.predict(x);
        CHECK(a.values() == b.values());
        CHECK(l.input_shape() == m->input_shape());
        CHECK(a.shape() == (m == &cnn ? Shape{3, 4} : Shape{2, 3}));
        // Different sizes from the same model.
        if (m == &cnn) CHECK(l.predict(random_tensor({1, 3, 32, 20})).shape() == (Shape{1, 4}));
        else CHECK(l.predict(Tensor({1, 30})).shape() == (Shape{1, 3}));

        l.set(std::make_unique<CategoricalCrossentropy>(), std::make_unique<Adam>(), nullptr);
        Tensor yl({x.dim(0)});
        CHECK_THROWS(l.train(x, yl, TrainOptions{}));
    }
}

// ================================================================ graph models (shortcuts)

namespace {

// Element at multi-index idx of t, broadcasting t's shape against `out` (right-aligned).
float bcast_at(const Tensor& t, const Shape& out, const std::vector<int64_t>& idx) {
    const size_t off = out.size() - t.shape().size();
    int64_t flat = 0;
    for (size_t d = 0; d < t.shape().size(); ++d) {
        const int64_t i = t.shape()[d] == 1 ? 0 : idx[d + off];
        flat = flat * t.shape()[d] + i;
    }
    return t[flat];
}

std::vector<int64_t> unravel(int64_t flat, const Shape& s) {
    std::vector<int64_t> idx(s.size());
    for (size_t k = s.size(); k-- > 0;) { idx[k] = flat % s[k]; flat /= s[k]; }
    return idx;
}

}  // namespace

TEST(broadcasting_binary_ops) {
    const std::pair<Shape, Shape> cases[] = {
        {{2, 3, 4}, {2, 3, 4}}, {{2, 3, 4, 5}, {2, 3, 1, 1}}, {{2, 1, 4}, {1, 3, 1}}, {{3, 5}, {5}},
        {{4, 6, 7}, {1, 6, 1}}, {{2, 8, 3}, {1, 8, 2}} /* bad */, {{1, 1}, {1, 1}}, {{5, 1, 3, 1}, {5, 4, 1, 2}},
    };
    for (size_t threads : {size_t(1), size_t(4)}) {
        ThreadPool::set_global_threads(threads);
        for (const auto& [sa, sb] : cases) {
            Tensor a = random_tensor(sa), b = random_tensor(sb, 0.5f, 2.0f);
            for (auto op : {Binary::Op::Add, Binary::Op::Sub, Binary::Op::Mul, Binary::Op::Div}) {
                Binary layer(op);
                Tensor y;
                if (sa == Shape{2, 8, 3}) { CHECK_THROWS(layer.forward_multi({&a, &b}, y, false)); continue; }
                layer.forward_multi({&a, &b}, y, false);
                const Shape out = broadcast_shapes(sa, sb);
                CHECK(y.shape() == out);
                double worst = 0;
                for (int64_t i = 0; i < y.size(); ++i) {
                    auto idx = unravel(i, out);
                    const float va = bcast_at(a, out, idx), vb = bcast_at(b, out, idx);
                    const float want = op == Binary::Op::Add ? va + vb : op == Binary::Op::Sub ? va - vb : op == Binary::Op::Mul ? va * vb : va / vb;
                    worst = std::max(worst, (double)std::fabs(y[i] - want));
                }
                CHECK(worst < 1e-6);
            }
        }
    }
    ThreadPool::set_global_threads(std::thread::hardware_concurrency());
    // Three-way add, and a big SE-style broadcast that splits across threads.
    Binary add(Binary::Op::Add);
    Tensor a = random_tensor({2, 3}), b = random_tensor({2, 3}), c = random_tensor({1, 3}), y;
    add.forward_multi({&a, &b, &c}, y, false);
    CHECK(std::fabs(y[4] - (a[4] + b[4] + c[1])) < 1e-6);
    Binary mul(Binary::Op::Mul);
    Tensor x = random_tensor({4, 64, 28, 28}), s = random_tensor({4, 64, 1, 1});
    mul.forward_multi({&x, &s}, y, false);
    CHECK(y[(3 * 64 + 17) * 784 + 300] == x[(3 * 64 + 17) * 784 + 300] * s[3 * 64 + 17]);
}

TEST(shape_ops_concat_slice_permute_reshape_mean) {
    Tensor a = random_tensor({2, 3, 4}), b = random_tensor({2, 5, 4}), y;
    Concat cat(1);
    cat.forward_multi({&a, &b}, y, false);
    CHECK(y.shape() == (Shape{2, 8, 4}));
    CHECK(y[(1 * 8 + 2) * 4 + 3] == a[(1 * 3 + 2) * 4 + 3] && y[(1 * 8 + 6) * 4 + 1] == b[(1 * 5 + 3) * 4 + 1]);
    Concat last(-1);
    Tensor c = random_tensor({2, 3, 2});
    last.forward_multi({&a, &c}, y, false);
    CHECK(y.shape() == (Shape{2, 3, 6}) && y[(1 * 3 + 1) * 6 + 5] == c[(1 * 3 + 1) * 2 + 1]);
    CHECK_THROWS(Concat(0).forward_multi({&a, &a}, y, false));

    // Python slicing rules
    Tensor v({1, 10}, std::vector<float>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
    Slice(1, 2, 5).forward(v, y, false);       CHECK(y.values() == (std::vector<float>{2, 3, 4}));
    Slice(1, -3).forward(v, y, false);         CHECK(y.values() == (std::vector<float>{7, 8, 9}));
    Slice(1, 1, Slice::kEnd, 3).forward(v, y, false); CHECK(y.values() == (std::vector<float>{1, 4, 7}));
    Slice(1, 0, -8).forward(v, y, false);      CHECK(y.values() == (std::vector<float>{0, 1}));
    Slice(1, 8, 100).forward(v, y, false);     CHECK(y.values() == (std::vector<float>{8, 9}));
    Slice(-1, 0, 2).forward(a, y, false);      CHECK(y.shape() == (Shape{2, 3, 2}) && y[5] == a[2 * 4 + 1]);

    Tensor p = random_tensor({2, 3, 4, 5});
    Permute perm({0, 2, 3, 1});
    perm.forward(p, y, false);
    CHECK(y.shape() == (Shape{2, 4, 5, 3}));
    bool ok = true;
    for (int n = 0; n < 2; ++n) for (int c2 = 0; c2 < 3; ++c2) for (int h = 0; h < 4; ++h) for (int w = 0; w < 5; ++w)
        ok = ok && y[((n * 4 + h) * 5 + w) * 3 + c2] == p[((n * 3 + c2) * 4 + h) * 5 + w];
    CHECK(ok);
    CHECK_THROWS(Permute({1, 0, 2}));

    Reshape rs({-1, 6});
    rs.forward(p, y, false);
    CHECK(y.shape() == (Shape{2, 10, 6}) && y.values() == p.values());
    CHECK(rs.output_shape({-1, 3, -1, 5}) == (Shape{-1, -1, 6}));
    CHECK_THROWS(Reshape({7}).forward(p, y, false));

    ReduceMean mean({2, 3}, true);
    mean.forward(p, y, false);
    CHECK(y.shape() == (Shape{2, 3, 1, 1}));
    double m = 0;
    for (int i = 0; i < 20; ++i) m += p[(1 * 3 + 2) * 20 + i];
    CHECK(std::fabs(y[5] - m / 20) < 1e-6);
    ReduceMean(std::vector<int>{-1}, false).forward(a, y, false);
    CHECK(y.shape() == (Shape{2, 3}));

    Flatten f2(2);
    f2.forward(p, y, false);
    CHECK(y.shape() == (Shape{2, 3, 20}));
    CHECK(Flatten(1, 2).output_shape({-1, 3, 4, 5}) == (Shape{-1, 12, 5}));

    Affine aff(-1.0f, 1.0f);   // 1 - x
    aff.forward(v, y, false);
    CHECK(y[3] == -2.0f);
}

TEST(upsample_matches_pytorch_formulas) {
    // nearest x2: each value repeated in a 2x2 block
    Tensor x({1, 1, 2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6}), y;
    Upsample("nearest", 2, 2).forward(x, y, false);
    CHECK(y.shape() == (Shape{1, 1, 4, 6}));
    CHECK(y[0] == 1 && y[1] == 1 && y[2] == 2 && y[6] == 1 && y[12] == 4 && y[23] == 6);
    // bilinear, align_corners=False, x2 of [0, 1] -> [0, 0.25, 0.75, 1] (PyTorch's values)
    Tensor r({1, 1, 1, 2}, std::vector<float>{0, 1});
    Upsample("bilinear", 1, 2).forward(r, y, false);
    CHECK(std::fabs(y[0] - 0.0f) < 1e-6 && std::fabs(y[1] - 0.25f) < 1e-6 && std::fabs(y[2] - 0.75f) < 1e-6 && std::fabs(y[3] - 1.0f) < 1e-6);
    // align_corners=True to size 3 of [0, 1] -> [0, 0.5, 1]
    Upsample("bilinear", 0, 0, 1, 3, true).forward(r, y, false);
    CHECK(std::fabs(y[1] - 0.5f) < 1e-6 && y[2] == 1.0f);
    // non-integer resize to a fixed size: nearest uses floor(dst * in/out)
    Tensor z({1, 1, 1, 5}, std::vector<float>{0, 1, 2, 3, 4});
    Upsample("nearest", 0, 0, 1, 3).forward(z, y, false);
    CHECK(y.values() == (std::vector<float>{0, 1, 3}));
    CHECK(Upsample("nearest", 2, 2).output_shape({-1, 8, -1, 5}) == (Shape{-1, 8, -1, 10}));
}

TEST(residual_graph_model_runs_saves_and_loads) {
    set_seed(3);
    // A ResNet-style block with a projection shortcut, an SE-style gate and a two-branch concat.
    Model m;
    m.add<Conv>(2, 3, 8, Window{3, 3, 1, 1, 1, 1, 1, 1});                 // 0
    m.add<ReLU>();                                                       // 1   block input
    m.add<Conv>(2, 8, 8, Window{3, 3, 1, 1, 1, 1, 1, 1});                 // 2
    m.add<ReLU>();                                                       // 3
    m.add<Conv>(2, 8, 8, Window{3, 3, 1, 1, 1, 1, 1, 1});                 // 4
    m.connect(std::make_unique<Binary>(Binary::Op::Add), {4, 1});        // 5   x + f(x)
    m.add<ReLU>();                                                       // 6
    m.add<AdaptivePool>(2, Pool::Mode::Avg, 1, 1);                       // 7   squeeze
    m.add<Conv>(2, 8, 8, Window{});                                      // 8
    m.add<Activation>(Activation::Kind::Hardsigmoid);                    // 9
    m.connect(std::make_unique<Binary>(Binary::Op::Mul), {6, 9});        // 10  excite
    m.connect(std::make_unique<Conv>(2, 8, 4, Window{}), {10});          // 11  branch a
    m.connect(std::make_unique<Conv>(2, 8, 4, Window{3, 3, 1, 1, 1, 1, 1, 1}), {10});   // 12  branch b
    m.connect(std::make_unique<Concat>(1), {11, 12});                    // 13
    m.connect(std::make_unique<Upsample>("nearest", 2, 2), {13});        // 14
    m.add<AdaptivePool>(2, Pool::Mode::Avg, 1, 1);
    m.add<Flatten>();
    m.add<Dense>(8, 3);
    m.set_input_shape({-1, 3, -1, -1});
    CHECK(!m.is_chain());
    for (size_t i = 0; i < m.size(); ++i) for (const Param& p : m.layer(i).params()) *p.value = random_tensor(p.value->shape(), -0.4f, 0.4f);

    Tensor x = random_tensor({2, 3, 9, 7});
    Tensor out = m.predict(x);
    CHECK(out.shape() == (Shape{2, 3}));

    // Same numbers computed by hand from the layers, to prove the wiring.
    auto run = [](Layer& l, const Tensor& in) { Tensor o; l.forward(in, o, false); return o; };
    Tensor a0 = run(m.layer(0), x), a1 = run(m.layer(1), a0), a2 = run(m.layer(2), a1), a3 = run(m.layer(3), a2), a4 = run(m.layer(4), a3);
    Tensor a5; m.layer(5).forward_multi({&a4, &a1}, a5, false);
    Tensor a6 = run(m.layer(6), a5), a7 = run(m.layer(7), a6), a8 = run(m.layer(8), a7), a9 = run(m.layer(9), a8);
    Tensor a10; m.layer(10).forward_multi({&a6, &a9}, a10, false);
    Tensor a11 = run(m.layer(11), a10), a12 = run(m.layer(12), a10);
    Tensor a13; m.layer(13).forward_multi({&a11, &a12}, a13, false);
    Tensor a17 = run(m.layer(17), run(m.layer(16), run(m.layer(15), run(m.layer(14), a13))));
    CHECK(a17.values() == out.values());

    const std::string path = tmp_path("graph.nnp");
    m.save(path);
    Model l = Model::load(path);
    CHECK(l.predict(x).values() == out.values());
    CHECK(l.inputs_of(5) == (std::vector<int>{4, 1}) && l.inputs_of(12) == (std::vector<int>{10}));   // 11 reads 10, the layer before: stored as a plain link
    CHECK(l.summary().find("<- 4,1") != std::string::npos);
    CHECK(l.predict(random_tensor({1, 3, 16, 16})).shape() == (Shape{1, 3}));
    l.set(std::make_unique<CategoricalCrossentropy>(), std::make_unique<Adam>(), nullptr);
    Tensor yl({2});
    CHECK_THROWS(l.train(x, yl, TrainOptions{}));
    CHECK_THROWS(m.connect(std::make_unique<ReLU>(), {99}));   // only earlier layers

    // Constant + broadcast: detection-style grid decode.
    Model d;
    d.add<Linear>();                                                               // 0: [N, 4, 2]
    d.connect(std::make_unique<Constant>(Tensor({1, 4, 2}, std::vector<float>{0, 0, 1, 0, 0, 1, 1, 1})), {-1});   // 1
    d.connect(std::make_unique<Binary>(Binary::Op::Add), {0, 1});                  // 2
    d.connect(std::make_unique<Affine>(8.0f, 0.0f), {2});                          // 3: * stride
    Tensor g({2, 4, 2}, 0.5f);
    Tensor gy = d.predict(g);
    CHECK(gy.shape() == (Shape{2, 4, 2}) && gy[2] == 12.0f && gy[8 + 7] == 12.0f && gy[0] == 4.0f);
    d.save(tmp_path("const.nnp"));
    CHECK(Model::load(tmp_path("const.nnp")).predict(g).values() == gy.values());
}

// ================================================================ transformers and tokenizer

namespace {

// BERT encoder written out with plain loops in double, straight from the paper / HF code.
std::vector<double> naive_bert(Bert& b, const Tensor& ids) {
    const BertConfig& c = b.cfg;
    const int64_t N = ids.dim(0), T = ids.dim(1), H = c.hidden, NH = c.heads, dh = H / NH;
    auto ln = [&](std::vector<double>& v, const Tensor& w, const Tensor& bias) {
        double m = 0, var = 0;
        for (double x : v) m += x;
        m /= H;
        for (double x : v) var += (x - m) * (x - m);
        var /= H;
        for (int64_t i = 0; i < H; ++i) v[i] = (v[i] - m) / std::sqrt(var + c.eps) * w[i] + bias[i];
    };
    auto lin = [](const std::vector<double>& x, const Tensor& W, const Tensor& bias) {
        std::vector<double> y(W.dim(0));
        for (int64_t o = 0; o < W.dim(0); ++o) {
            double s = bias[o];
            for (int64_t i = 0; i < W.dim(1); ++i) s += W[o * W.dim(1) + i] * x[i];
            y[o] = s;
        }
        return y;
    };
    std::vector<double> result;
    for (int64_t n = 0; n < N; ++n) {
        std::vector<std::vector<double>> x(T, std::vector<double>(H));
        std::vector<bool> real(T);
        for (int64_t t = 0; t < T; ++t) {
            const int64_t id = (int64_t)ids[n * T + t];
            real[t] = id != c.pad_id;
            for (int64_t i = 0; i < H; ++i) x[t][i] = b.word_embeddings[id * H + i] + b.position_embeddings[t * H + i] + (c.type_vocab ? b.token_type_embeddings[i] : 0.0);
            ln(x[t], b.emb_ln_weight, b.emb_ln_bias);
        }
        for (auto& blk : b.blocks) {
            std::vector<std::vector<double>> q(T), k(T), v(T), ctx(T, std::vector<double>(H, 0.0));
            for (int64_t t = 0; t < T; ++t) { q[t] = lin(x[t], blk.q_weight, blk.q_bias); k[t] = lin(x[t], blk.k_weight, blk.k_bias); v[t] = lin(x[t], blk.v_weight, blk.v_bias); }
            for (int64_t h = 0; h < NH; ++h)
                for (int64_t i = 0; i < T; ++i) {
                    std::vector<double> s(T);
                    double mx = -1e300;
                    for (int64_t j = 0; j < T; ++j) {
                        double d = 0;
                        for (int64_t e = 0; e < dh; ++e) d += q[i][h * dh + e] * k[j][h * dh + e];
                        s[j] = real[j] ? d / std::sqrt((double)dh) : -1e300;
                        mx = std::max(mx, s[j]);
                    }
                    double sum = 0;
                    for (auto& z : s) { z = std::exp(z - mx); sum += z; }
                    for (int64_t j = 0; j < T; ++j)
                        for (int64_t e = 0; e < dh; ++e) ctx[i][h * dh + e] += s[j] / sum * v[j][h * dh + e];
                }
            for (int64_t t = 0; t < T; ++t) {
                auto a = lin(ctx[t], blk.o_weight, blk.o_bias);
                for (int64_t i = 0; i < H; ++i) a[i] += x[t][i];
                ln(a, blk.ln1_weight, blk.ln1_bias);
                auto f = lin(a, blk.ffn1_weight, blk.ffn1_bias);
                for (auto& z : f) z = 0.5 * z * (1 + std::erf(z / std::sqrt(2.0)));
                auto g = lin(f, blk.ffn2_weight, blk.ffn2_bias);
                for (int64_t i = 0; i < H; ++i) g[i] += a[i];
                ln(g, blk.ln2_weight, blk.ln2_bias);
                x[t] = g;
            }
        }
        if (c.pooling == "none") { for (auto& r : x) result.insert(result.end(), r.begin(), r.end()); continue; }
        std::vector<double> p(H, 0.0);
        if (c.pooling == "cls") p = x[0];
        else {
            int cnt = 0;
            for (int64_t t = 0; t < T; ++t) if (real[t]) { ++cnt; for (int64_t i = 0; i < H; ++i) p[i] += x[t][i]; }
            for (auto& z : p) z /= cnt;
        }
        if (c.normalize) { double s = 0; for (double z : p) s += z * z; for (auto& z : p) z /= std::sqrt(s); }
        result.insert(result.end(), p.begin(), p.end());
    }
    return result;
}

json::Value test_vocab_config() {
    json::Value c = json::Value::object();
    json::Value v = json::Value::array();
    for (const char* w : {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "the", "cafe", "##s", "chicken", "burger", "!", "5", "##g", "creme",
                          "brulee", ",", "jalapeno", "pho", "\xe4\xb8\xad", "\xe6\x96\x87", "100", "##k", "##cal", "-", "free"})
        v.push_back(w);
    c["vocab"] = v;
    c["lowercase"] = true;
    c["max_length"] = 8;
    return c;
}

}  // namespace

TEST(bert_encoder_matches_definition) {
    set_seed(4);
    for (const char* pooling : {"none", "cls", "mean"}) {
        BertConfig c;
        c.vocab_size = 20; c.hidden = 8; c.layers = 2; c.heads = 2; c.intermediate = 12; c.max_positions = 10;
        c.pooling = pooling;
        c.normalize = std::string(pooling) == "mean";
        Bert b(c);
        for (const Param& p : b.params()) *p.value = random_tensor(p.value->shape(), -0.5f, 0.5f);
        for (auto& blk : b.blocks) { blk.ln1_weight.fill(1.0f); blk.ln2_weight.fill(1.0f); }
        Tensor ids({2, 6}, std::vector<float>{2, 5, 7, 9, 3, 0,     // last token is padding
                                              2, 11, 3, 0, 0, 0});
        Tensor y;
        b.forward(ids, y, false);
        CHECK(y.shape() == (std::string(pooling) == "none" ? Shape{2, 6, 8} : Shape{2, 8}));
        const auto want = naive_bert(b, ids);
        double worst = 0;
        for (int64_t i = 0; i < y.size(); ++i) {
            if (std::string(pooling) == "none" && (i / 8) % 6 >= ((i / 48) == 0 ? 5 : 3)) continue;   // padded positions: undefined
            worst = std::max(worst, std::fabs(y[i] - want[(size_t)i]));
        }
        if (worst > 1e-4) { std::printf("  FAIL bert pooling=%s: max diff %.3g\n", pooling, worst); ++g_failures; }
        // Padding must not change the real tokens' result.
        Tensor solo({1, 3}, std::vector<float>{2, 11, 3}), ys;
        b.forward(solo, ys, false);
        if (std::string(pooling) != "none") for (int i = 0; i < 8; ++i) CHECK(std::fabs(ys[i] - y[8 + i]) < 1e-5);
    }
    // save / load through a model
    BertConfig c;
    c.vocab_size = 24; c.hidden = 8; c.layers = 1; c.heads = 4; c.intermediate = 16; c.max_positions = 8; c.type_vocab = 0;
    c.pooling = "mean"; c.normalize = true;
    Model m;
    m.add<Bert>(c);
    m.add<Dense>(8, 3);
    for (size_t i = 0; i < m.size(); ++i) for (const Param& p : m.layer(i).params()) *p.value = random_tensor(p.value->shape());
    m.set_input_shape({-1, -1});
    m.tokenizer_config = test_vocab_config();
    m.save(tmp_path("bert.nnp"));
    Model l = Model::load(tmp_path("bert.nnp"));
    WordPieceTokenizer tok(l.tokenizer_config);
    Tensor ids = tok.encode_batch({"chicken burger", "the cafe!"});
    CHECK(l.predict(ids).values() == m.predict(ids).values());
    CHECK_THROWS(l.predict(Tensor({1, 9}, 2.0f)));   // longer than max_positions
}

TEST(wordpiece_tokenizer) {
    WordPieceTokenizer tok(test_vocab_config());
    auto pieces = [&](const std::string& s) {
        std::string out;
        for (const std::string& p : tok.tokenize(s)) out += (out.empty() ? "" : " ") + p;
        return out;
    };
    CHECK(pieces("Caf\xc3\xa9 Cr\xc3\xa8me Br\xc3\xbbl\xc3\xa9" "e!") == "cafe creme brulee !");   // accents stripped, punctuation split
    CHECK(pieces("chickens,5g") == "chicken ##s , 5 ##g");
    CHECK(pieces("PH\xe1\xbb\x9e") == "pho");                                                  // Vietnamese capital O with horn and hook
    CHECK(pieces("JALAPE\xc3\x91O") == "jalapeno");
    CHECK(pieces("\xe4\xb8\xad\xe6\x96\x87") == "\xe4\xb8\xad \xe6\x96\x87");               // CJK split per character
    CHECK(pieces("chick\xe2\x80\x8b" "en") == "chicken");                                      // zero-width space removed
    CHECK(pieces("\tthe\xc2\xa0" "burger\n") == "the burger");                                 // tab, no-break space
    CHECK(pieces("100kcal sugar-free") == "100 ##k ##cal [UNK] - free");
    CHECK(pieces("cafe\xcc\x81") == "cafe");                                                   // combining accent dropped
    auto ids = tok.encode("chicken burger");
    CHECK(ids == (std::vector<int64_t>{2, 7, 8, 3}));
    CHECK(tok.encode("the the the the the the the the the").size() == 8);                    // truncated to max_length
    CHECK(tok.encode("the the the the the the the the the").back() == 3);
    Tensor batch = tok.encode_batch({"the", "chicken burger !"});
    CHECK(batch.shape() == (Shape{2, 5}));
    CHECK(batch[3] == 0 && batch[4] == 0 && batch[2] == 3);                                   // padded with [PAD]
    json::Value bad = test_vocab_config();
    bad["unk_token"] = "<unk>";
    CHECK_THROWS(WordPieceTokenizer{bad});
}

// ================================================================ images and detection

TEST(images_and_preprocessing) {
    // A 5x4 PPM written by hand: pixel (x, y) = (10x, 20y, 7)
    const std::string path = tmp_path("img.ppm");
    {
        std::ofstream f(path, std::ios::binary);
        f << "P6\n5 4\n255\n";
        for (int y = 0; y < 4; ++y) for (int x = 0; x < 5; ++x) f << (char)(10 * x) << (char)(20 * y) << (char)7;
    }
    Image img = load_image(path);
    CHECK(img.width == 5 && img.height == 4);
    CHECK(img.rgb[(2 * 5 + 3) * 3] == 30 && img.rgb[(2 * 5 + 3) * 3 + 1] == 40);
    CHECK_THROWS(load_image(tmp_path("missing.png")));

    Preprocess p;
    p.height = 8; p.width = 8;
    Placement pl;
    Tensor x = preprocess(img, p, &pl);
    CHECK(x.shape() == (Shape{1, 3, 8, 8}));
    CHECK(pl.resized_w == 8 && pl.resized_h == 6 && std::fabs(pl.scale - 1.6) < 1e-12);          // letterbox: 5x4 * 1.6
    CHECK(std::fabs(x[0] - 0.0f) < 1e-6 && std::fabs(x[64 + 0] - 0.0f) < 1e-6);                     // top-left pixel kept
    CHECK(std::fabs(x[2 * 64 + 5 * 8 + 3] - 7.0f / 255) < 1e-6);                                    // flat blue channel
    CHECK(std::fabs(x[7 * 8 + 2] - 114.0f / 255) < 1e-6);                                           // padding row
    // Interior value = the bilinear resize of the red plane.
    std::vector<float> red(20), want(48);
    for (int i = 0; i < 20; ++i) red[i] = img.rgb[i * 3];
    resize_bilinear(red.data(), 4, 5, want.data(), 6, 8, false);
    CHECK(std::fabs(x[3 * 8 + 5] - want[3 * 8 + 5] / 255) < 1e-6);
    p.bgr = true;
    CHECK(std::fabs(preprocess(img, p)[0] - 7.0f / 255) < 1e-6);                                   // channels swapped
}

TEST(nms_and_detector) {
    auto D = [](float x1, float y1, float x2, float y2, float s, int64_t c) { Detection d; d.x1 = x1; d.y1 = y1; d.x2 = x2; d.y2 = y2; d.score = s; d.cls = c; return d; };
    // Two heavily overlapping boxes of class 0, one of class 1 in the same place, one far away.
    auto kept = nms({D(0, 0, 10, 10, 0.8f, 0), D(1, 1, 11, 11, 0.9f, 0), D(0, 0, 10, 10, 0.7f, 1), D(50, 50, 60, 60, 0.6f, 0)}, 0.5f);
    CHECK(kept.size() == 3);
    CHECK(kept[0].score == 0.9f && kept[1].cls == 1 && kept[2].x1 == 50);
    // IoU exactly 0.5 is kept (torchvision drops only > threshold): [0,0,10,10] vs [0,0,10,5] -> 50/100
    CHECK(nms({D(0, 0, 10, 10, 0.9f, 0), D(0, 0, 10, 5, 0.8f, 0)}, 0.5f).size() == 2);
    CHECK(nms({D(0, 0, 10, 10, 0.9f, 0), D(0, 0, 10, 5, 0.8f, 0)}, 0.49f).size() == 1);
    CHECK(nms({D(0, 0, 1, 1, 0.9f, 0), D(5, 5, 6, 6, 0.8f, 0), D(9, 9, 10, 10, 0.7f, 0)}, 0.5f, 2).size() == 2);

    // Model output rows: cx, cy, w, h, objectness, p(class 0), p(class 1)
    Tensor out({1, 3, 7}, std::vector<float>{10, 10, 4, 4, 0.9f, 0.2f, 0.8f,    // class 1, score 0.72
                                             10, 10, 4, 4, 0.9f, 0.1f, 0.3f,    // score 0.27 < conf
                                             30, 20, 8, 2, 0.5f, 1.0f, 0.0f});  // class 0, score 0.5
    auto dets = decode_detections(out, 0.3f, 0.5f)[0];
    CHECK(dets.size() == 2 && dets[0].cls == 1 && std::fabs(dets[0].score - 0.72f) < 1e-6 && dets[0].x1 == 8 && dets[1].y2 == 21);

    // A "model" that always outputs those boxes, on a 20x10 image letterboxed into 10x10 (scale 0.5).
    Model m;
    m.add<Constant>(out);
    json::Value det = json::Value::object();
    Preprocess p;
    p.height = 10; p.width = 10;
    det["preprocess"] = p.to_json();
    json::Value labels = json::Value::array();
    labels.push_back("circle");
    labels.push_back("square");
    det["labels"] = labels;
    m.metadata["detection"] = det;
    m.save(tmp_path("det.nnp"));
    Detector d(Model::load(tmp_path("det.nnp")));
    Image img;
    img.width = 20; img.height = 10;
    img.rgb.assign(600, 128);
    auto found = d.detect(img);
    CHECK(found.size() == 2 && d.labels[(size_t)found[0].cls] == "square");
    // box 0: input (8,8)-(12,12) / 0.5 -> (16,16)-(24,24), clipped to the 20x10 image -> (16,10)-(20,10)
    CHECK(found[0].x1 == 16 && found[0].x2 == 20 && found[0].y1 == 10 && found[0].y2 == 10);
}

TEST(pad_layer_matches_definition) {
    set_seed(9);
    Tensor x = random_tensor({2, 3, 4, 5});
    Pad p({{0, 2}, {1, 2}, {3, 0}}, 0.5f);   // channels +0/+2, height +1/+2, width +3/+0
    Tensor y;
    p.forward(x, y, false);
    CHECK(y.shape() == (Shape{2, 5, 7, 8}));
    bool ok = true;
    for (int64_t n = 0; n < 2; ++n)
        for (int64_t c = 0; c < 5; ++c)
            for (int64_t h = 0; h < 7; ++h)
                for (int64_t w = 0; w < 8; ++w) {
                    const int64_t ic = c, ih = h - 1, iw = w - 3;
                    const bool inside = ic < 3 && ih >= 0 && ih < 4 && iw >= 0 && iw < 5;
                    const float want = inside ? x[((n * 3 + ic) * 4 + ih) * 5 + iw] : 0.5f;
                    ok = ok && y[((n * 5 + c) * 7 + h) * 8 + w] == want;
                }
    CHECK(ok);
    CHECK_THROWS(Pad({{-1, 0}}, 0.0f));
    Model m;
    m.add<Pad>(std::vector<std::pair<int64_t, int64_t>>{{0, 0}, {1, 2}, {1, 2}}, 0.0f);
    m.set_input_shape({-1, 3, -1, -1});
    m.save(tmp_path("pad.nnp"));
    CHECK(Model::load(tmp_path("pad.nnp")).predict(x).values() == m.predict(x).values());
}

TEST(detection_keypoints) {
    // [cx, cy, w, h, obj, p(face), k0x, k0y, k1x, k1y]
    Tensor out({1, 2, 10}, std::vector<float>{20, 20, 10, 10, 0.9f, 1.0f, 18, 17, 22, 17,
                                              21, 21, 10, 10, 0.8f, 1.0f, 19, 18, 23, 18});
    auto d = decode_detections(out, 0.5f, 0.5f, 300, 2)[0];
    CHECK(d.size() == 1 && d[0].keypoints == (std::vector<float>{18, 17, 22, 17}));
    CHECK_THROWS(decode_detections(out, 0.5f, 0.5f, 300, 3));   // 5 + 1 + 6 > 10
    Model m;
    m.add<Constant>(out);
    json::Value det = json::Value::object();
    Preprocess p;
    p.height = 40; p.width = 40;
    det["preprocess"] = p.to_json();
    det["keypoints"] = 2;
    m.metadata["detection"] = det;
    Detector dt(m);
    Image img;
    img.width = 80; img.height = 80;   // scale 0.5: keypoints double
    img.rgb.assign(80 * 80 * 3, 0);
    auto f = dt.detect(img);
    CHECK(f.size() == 1 && f[0].keypoints == (std::vector<float>{36, 34, 44, 34}));
}

TEST(byte_tokenizer_and_text_encoder) {
    json::Value c = json::Value::object();
    c["type"] = "bytes";
    c["max_length"] = 5;
    c["min_length"] = 4;
    c["lowercase"] = true;
    auto enc = make_text_encoder(c);
    CHECK(enc->encode("Hi!") == (std::vector<int64_t>{'h' + 1, 'i' + 1, '!' + 1}));
    CHECK(enc->encode("abcdefgh").size() == 5);
    CHECK(enc->encode("\xc3\xa9") == (std::vector<int64_t>{0xC3 + 1, 0xA9 + 1}));   // raw UTF-8 bytes
    Tensor b = enc->encode_batch({"a", "bb"});
    CHECK(b.shape() == (Shape{2, 4}) && b[1] == 0 && b[4] == 'b' + 1 && b[7] == 0);   // min_length 4, pad 0
    json::Value bad = json::Value::object();
    bad["type"] = "sentencepiece";
    CHECK_THROWS(make_text_encoder(bad));
}

TEST(ctc_decode_and_ocr_preprocess) {
    OcrSettings s;
    s.charset = {"a", "b", "\xc3\xa9"};
    // steps: a a blank a b b é blank  -> "aabé"
    const int path[] = {1, 1, 0, 1, 2, 2, 3, 0};
    std::vector<float> scores(8 * 4, -5.0f);
    for (int t = 0; t < 8; ++t) scores[static_cast<size_t>(t * 4 + path[t])] = 5.0f;
    OcrResult r = ctc_greedy_decode(scores.data(), 8, 4, s);
    CHECK(r.text == "aab\xc3\xa9");
    const double p = std::exp(5.0) / (std::exp(5.0) + 3 * std::exp(-5.0));
    CHECK(std::fabs(r.confidence - p) < 1e-5);
    CHECK_THROWS(ctc_greedy_decode(scores.data(), 8, 3, s));

    Image img;
    img.width = 40; img.height = 10;
    img.rgb.assign(400 * 3, 0);
    for (int64_t i = 0; i < 400; ++i) { img.rgb[i * 3] = 255; img.rgb[i * 3 + 1] = 255; img.rgb[i * 3 + 2] = 255; }
    s.height = 20;
    Tensor x = ocr_preprocess(img, s);
    CHECK(x.shape() == (Shape{1, 1, 20, 80}) && std::fabs(x[0] - 1.0f) < 1e-5);   // white -> (1 - 0.5) / 0.5
    img.width = 4; img.height = 10; img.rgb.assign(40 * 3, 0);
    CHECK(ocr_preprocess(img, s).dim(3) == 32);   // min_width
}

TEST(area_resize_and_classifier) {
    set_seed(12);
    Tensor src = random_tensor({1, 1, 23, 37});
    AdaptivePool ap(2, Pool::Mode::Avg, 7, 10);   // F.interpolate(mode="area") is adaptive average pooling
    Tensor want;
    ap.forward(src, want, false);
    std::vector<float> got(70);
    resize_area(src.data(), 23, 37, got.data(), 7, 10);
    double worst = 0;
    for (int i = 0; i < 70; ++i) worst = std::max(worst, std::fabs(static_cast<double>(got[static_cast<size_t>(i)]) - want[i]));
    CHECK(worst < 1e-5);

    Model m;
    m.add<Constant>(Tensor({1, 3}, std::vector<float>{0.2f, 0.7f, 0.1f}));
    json::Value c = json::Value::object(), labels = json::Value::array();
    Preprocess p;
    p.height = 8; p.width = 8; p.filter = "area";
    c["preprocess"] = p.to_json();
    for (const char* l : {"cat", "dog", "fish"}) labels.push_back(l);
    c["labels"] = labels;
    m.metadata["classify"] = c;
    ImageClassifier clf(m);
    Image img;
    img.width = 30; img.height = 20; img.rgb.assign(600 * 3, 50);
    auto top = clf.classify(img, 2);
    CHECK(top.size() == 2 && clf.labels[static_cast<size_t>(top[0].cls)] == "dog" && top[1].cls == 0);
    CHECK(std::fabs(preprocess(img, clf.pre)[0] - 50.0f / 255) < 1e-6);
}

int main() {
    std::printf("neuralnet tests (%zu threads)\n", ThreadPool::global().concurrency());
    for (auto& t : registry()) {
        g_current = t.name;
        int before = g_failures;
        try {
            t.fn();
        } catch (const std::exception& e) {
            std::printf("  FAIL uncaught exception: %s\n", e.what());
            ++g_failures;
        }
        std::printf("%s %s\n", g_failures == before ? "ok  " : "FAIL", t.name);
    }
    std::printf("%s: %d failure(s)\n", g_failures ? "FAILED" : "PASSED", g_failures);
    return g_failures ? 1 : 0;
}

TEST(text_lines_decode_and_crop) {
    // 10x10 map at stride 4: one real line, one faint blob (mean < box_threshold), one speck (< min_pixels).
    std::vector<float> p(100, 0.0f);
    for (int y = 2; y <= 3; ++y) for (int x = 1; x <= 6; ++x) p[y * 10 + x] = 0.9f;
    p[6 * 10 + 2] = p[6 * 10 + 3] = 0.4f;
    p[8 * 10 + 8] = 0.95f;
    TextLineSettings s;
    auto lines = decode_text_lines(p.data(), 10, 10, s, 1.0, 1.0, 100, 100);
    CHECK(lines.size() == 1);
    // cells x 1..6, y 2..3 -> input (4, 8)-(28, 16); height 8 grown by 0.2 * 8 / 0.6 = 8/3 on every side
    const float g = 8.0f / 3.0f;
    CHECK(std::fabs(lines[0].x1 - (4 - g)) < 1e-4 && std::fabs(lines[0].y1 - (8 - g)) < 1e-4 &&
          std::fabs(lines[0].x2 - (28 + g)) < 1e-4 && std::fabs(lines[0].y2 - (16 + g)) < 1e-4 &&
          std::fabs(lines[0].score - 0.9f) < 1e-6);
    // scale 0.5 (image twice the model input) doubles the box; clipping keeps it inside a small image
    auto big = decode_text_lines(p.data(), 10, 10, s, 0.5, 0.5, 40, 40);
    CHECK(big.size() == 1 && std::fabs(big[0].x1 - 2 * (4 - g)) < 1e-4 && big[0].x2 == 40);

    Image img;
    img.width = 4; img.height = 3;
    for (int i = 0; i < 12; ++i) for (int c = 0; c < 3; ++c) img.rgb.push_back(static_cast<uint8_t>(i));
    Image c = crop_image(img, 1.5, 0.2, 3.1, 1.9);   // -> x 1..4, y 0..2
    CHECK(c.width == 3 && c.height == 2 && c.rgb[0] == 1 && c.rgb[3 * 3] == 5);
    Image one = crop_image(img, 9, 9, 9, 9);          // outside: clipped to a single pixel
    CHECK(one.width == 1 && one.height == 1 && one.rgb[0] == 11);
}
