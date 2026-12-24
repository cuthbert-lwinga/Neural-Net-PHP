#include "neuralnet/model.h"

#include "neuralnet/conv.h"
#include "neuralnet/format.h"
#include "neuralnet/graph.h"
#include "neuralnet/layers.h"
#include "neuralnet/recurrent.h"
#include "neuralnet/transformer.h"
#include "neuralnet/random.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace nn {

namespace {
constexpr const char* kProducer = "neuralnet-cpp 0.6.0";

json::Value shape_json(const Shape& s) {
    json::Value a = json::Value::array();
    for (int64_t d : s) a.push_back(d);
    return a;
}

Shape shape_from_json(const json::Value& v) {
    Shape s;
    for (const json::Value& d : v.items()) s.push_back(d.is_null() ? -1 : d.as_int());
    return s;
}
}  // namespace

// ---------------------------------------------------------------------------- copy

Model::Model(const Model& other)
    : metadata(other.metadata),
      loss_(other.loss_ ? other.loss_->clone() : nullptr),
      accuracy_(other.accuracy_ ? other.accuracy_->clone() : nullptr),
      input_shape_(other.input_shape_) {
    for (const auto& l : other.layers_) layers_.push_back(l->clone());
    inputs_ = other.inputs_;
    tokenizer_config = other.tokenizer_config;
}

Model& Model::operator=(const Model& other) {
    if (this != &other) {
        Model copy(other);
        *this = std::move(copy);
    }
    return *this;
}

// ---------------------------------------------------------------------------- building

Layer& Model::add(std::unique_ptr<Layer> layer) {
    if (!layer) throw std::invalid_argument("model: null layer");
    layers_.push_back(std::move(layer));
    inputs_.emplace_back();
    if (!input_shape_.empty()) set_input_shape(input_shape_);  // re-check the chain
    return *layers_.back();
}

int Model::connect(std::unique_ptr<Layer> layer, std::vector<int> inputs) {
    const int index = static_cast<int>(layers_.size());
    for (int i : inputs)
        if (i < -1 || i >= index)
            throw std::invalid_argument("model: layer " + std::to_string(index) + " can only read earlier layers or the input (-1), not " + std::to_string(i));
    if (!layer) throw std::invalid_argument("model: null layer");
    layers_.push_back(std::move(layer));
    inputs_.push_back(std::move(inputs));
    if (!input_shape_.empty()) set_input_shape(input_shape_);
    return index;
}

bool Model::is_chain() const {
    for (size_t i = 0; i < inputs_.size(); ++i) {
        const auto& in = inputs_[i];
        if (in.empty()) continue;
        if (in.size() != 1 || in[0] != static_cast<int>(i) - 1) return false;
    }
    return true;
}

void Model::set(std::unique_ptr<Loss> loss, std::unique_ptr<Optimizer> optimizer, std::unique_ptr<Accuracy> accuracy) {
    loss_ = std::move(loss);
    optimizer_ = std::move(optimizer);
    accuracy_ = std::move(accuracy);
    accuracy_ready_ = false;
}

void Model::set_input_shape(const Shape& shape) {
    if (shape.empty()) throw std::invalid_argument("model: empty input shape");
    std::vector<Shape> shapes(layers_.size());
    for (size_t i = 0; i < layers_.size(); ++i) {
        std::vector<Shape> in;
        if (inputs_[i].empty()) in.push_back(i == 0 ? shape : shapes[i - 1]);
        else for (int k : inputs_[i]) in.push_back(k < 0 ? shape : shapes[static_cast<size_t>(k)]);
        try {
            shapes[i] = layers_[i]->output_shape_multi(in);
        } catch (const std::exception& e) {
            throw std::invalid_argument("model: layer " + std::to_string(i) + " (" + layers_[i]->type() + "): " + e.what());
        }
    }
    input_shape_ = shape;
}

bool Model::softmax_cce() const {
    return !layers_.empty() && dynamic_cast<const Softmax*>(layers_.back().get()) &&
           dynamic_cast<const CategoricalCrossentropy*>(loss_.get());
}

int64_t Model::parameter_count() const {
    int64_t n = 0;
    for (const auto& l : layers_)
        for (const Param& p : const_cast<Layer&>(*l).params()) n += p.value->size();
    return n;
}

double Model::regularization_loss() const {
    double r = 0.0;
    for (const auto& l : layers_) r += l->regularization_loss();
    return r;
}

// ---------------------------------------------------------------------------- running

const Tensor& Model::forward(const Tensor& x, bool training) {
    if (layers_.empty()) throw std::logic_error("model: no layers");
    if (acts_.size() != layers_.size()) acts_.assign(layers_.size(), Tensor());
    std::vector<const Tensor*> in;
    for (size_t i = 0; i < layers_.size(); ++i) {
        in.clear();
        if (inputs_[i].empty()) in.push_back(i == 0 ? &x : &acts_[i - 1]);
        else for (int k : inputs_[i]) in.push_back(k < 0 ? &x : &acts_[static_cast<size_t>(k)]);
        try {
            layers_[i]->forward_multi(in, acts_[i], training);
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument("model: layer " + std::to_string(i) + " (" + layers_[i]->type() + "): " + e.what());
        }
    }
    return acts_.back();
}

double Model::backward(const Tensor& target) {
    if (!loss_) throw std::logic_error("model: no loss set");
    if (acts_.size() != layers_.size()) throw std::logic_error("model: backward() before forward()");
    const Tensor& out = acts_.back();
    const double data_loss = loss_->compute(out, target, nullptr);

    int64_t start = static_cast<int64_t>(layers_.size()) - 1;
    if (softmax_cce()) {
        // Skip the softmax layer: the combined gradient goes straight to its input.
        static_cast<CategoricalCrossentropy*>(loss_.get())->softmax_gradient(out, target, grad_a_);
        --start;
    } else {
        loss_->compute(out, target, &grad_a_);
    }
    Tensor* g = &grad_a_;
    Tensor* next = &grad_b_;
    for (int64_t i = start; i >= 0; --i) {
        layers_[static_cast<size_t>(i)]->backward(*g, *next);
        std::swap(g, next);
    }
    return data_loss;
}

namespace {

void check_trainable(const Model& m, const std::vector<std::unique_ptr<Layer>>& layers) {
    if (!m.loss() || !m.optimizer()) throw std::logic_error("model: call set(loss, optimizer, accuracy) before train()");
    if (!m.is_chain())
        throw std::logic_error("model: graph models (with shortcuts or branches) can't be trained in C++ yet; train in PyTorch and export");
    for (size_t i = 0; i < layers.size(); ++i)
        if (!layers[i]->supports_training())
            throw std::logic_error("model: layer " + std::to_string(i) + " (" + layers[i]->type() +
                                   ") can't be trained in C++ yet; train in PyTorch and export, then use predict()");
}

}  // namespace

Metrics Model::train_epoch(const Tensor& X, const Tensor& y, const std::vector<int64_t>& order_in, int64_t batch_size,
                           int64_t print_every) {
    check_trainable(*this, layers_);
    if (X.rows() != y.rows()) throw std::invalid_argument("model: X has " + std::to_string(X.rows()) + " rows but y has " + std::to_string(y.rows()));
    if (batch_size < 0) throw std::invalid_argument("model: batch_size must be >= 0");
    const int64_t n = X.rows();
    if (n == 0) throw std::invalid_argument("model: no training rows");
    if (!order_in.empty()) {
        if (static_cast<int64_t>(order_in.size()) != n) throw std::invalid_argument("model: order must list every row once");
        for (int64_t r : order_in)
            if (r < 0 || r >= n) throw std::invalid_argument("model: order has a row index out of range");
    }
    if (accuracy_ && !accuracy_ready_) {
        accuracy_->init(y);
        accuracy_ready_ = true;
    }
    const int64_t batch = (batch_size == 0 || batch_size > n) ? n : batch_size;
    const int64_t steps = (n + batch - 1) / batch;
    bool identity = true;
    for (int64_t i = 0; i < static_cast<int64_t>(order_in.size()) && identity; ++i) identity = order_in[static_cast<size_t>(i)] == i;
    std::vector<int64_t> order;
    if (!identity) order = order_in;

    std::vector<Param> params;
    for (auto& l : layers_)
        for (const Param& p : l->params()) params.push_back(p);

    double loss_sum = 0.0;
    int64_t seen = 0, correct = 0, counted = 0;
    for (int64_t step = 0; step < steps; ++step) {
        const int64_t start = step * batch;
        const int64_t count = std::min(batch, n - start);
        const Tensor* bx = &X;
        const Tensor* by = &y;
        if (!identity) {
            batch_x_.gather_rows(X, order.data() + start, count);
            batch_y_.gather_rows(y, order.data() + start, count);
            bx = &batch_x_;
            by = &batch_y_;
        } else if (count != n) {
            batch_x_ = X.slice_rows(start, count);
            batch_y_ = y.slice_rows(start, count);
            bx = &batch_x_;
            by = &batch_y_;
        }
        const Tensor& out = forward(*bx, true);
        if (accuracy_) {
            auto [c, t] = accuracy_->count(out, *by);
            correct += c;
            counted += t;
        }
        const double data_loss = backward(*by);
        loss_sum += data_loss * static_cast<double>(count);
        seen += count;
        optimizer_->pre_update();
        for (const Param& p : params) optimizer_->update(p);
        optimizer_->post_update();
        if (print_every > 0 && (step % print_every == 0 || step == steps - 1))
            std::printf("  step %lld/%lld  loss %.4f  lr %.6g\n", static_cast<long long>(step + 1),
                        static_cast<long long>(steps), data_loss, optimizer_->current_learning_rate);
    }
    Metrics m;
    m.data_loss = loss_sum / static_cast<double>(std::max<int64_t>(1, seen));
    m.regularization_loss = regularization_loss();
    m.loss = m.data_loss + m.regularization_loss;
    m.accuracy = counted ? static_cast<double>(correct) / static_cast<double>(counted) : NAN;
    return m;
}

std::vector<EpochStats> Model::train(const Tensor& X, const Tensor& y, const TrainOptions& o) {
    check_trainable(*this, layers_);
    if (X.rows() != y.rows()) throw std::invalid_argument("model: X has " + std::to_string(X.rows()) + " rows but y has " + std::to_string(y.rows()));
    if (o.epochs < 1 || o.batch_size < 0) throw std::invalid_argument("model: epochs must be >= 1 and batch_size >= 0");
    if ((o.val_x == nullptr) != (o.val_y == nullptr)) throw std::invalid_argument("model: give both val_x and val_y, or neither");
    const int64_t n = X.rows();
    const int64_t batch = (o.batch_size == 0 || o.batch_size > n) ? n : o.batch_size;
    if (accuracy_) {
        accuracy_->init(y);
        accuracy_ready_ = true;
    }
    std::vector<int64_t> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), 0);

    std::vector<EpochStats> history;
    for (int epoch = 1; epoch <= o.epochs; ++epoch) {
        const auto t0 = std::chrono::steady_clock::now();
        if (o.shuffle && batch < n) std::shuffle(order.begin(), order.end(), rng());
        EpochStats st;
        st.epoch = epoch;
        st.train = train_epoch(X, y, order, batch, o.verbose ? o.print_every : 0);
        if (o.val_x) st.validation = evaluate(*o.val_x, *o.val_y, batch);
        st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        history.push_back(st);
        if (o.verbose) {
            std::printf("epoch %d/%d  loss %.4f (data %.4f, reg %.4f)", epoch, o.epochs, st.train.loss, st.train.data_loss,
                        st.train.regularization_loss);
            if (accuracy_) std::printf("  acc %.3f", st.train.accuracy);
            if (o.val_x) {
                std::printf("  | val loss %.4f", st.validation.data_loss);
                if (accuracy_) std::printf("  acc %.3f", st.validation.accuracy);
            }
            std::printf("  | %.2fs  lr %.6g\n", st.seconds, optimizer_->current_learning_rate);
            std::fflush(stdout);
        }
    }
    return history;
}

Metrics Model::evaluate(const Tensor& X, const Tensor& y, int64_t batch_size) {
    if (!loss_) throw std::logic_error("model: no loss set");
    if (X.rows() != y.rows()) throw std::invalid_argument("model: X and y have different row counts");
    const int64_t n = X.rows();
    const int64_t batch = (batch_size <= 0 || batch_size > n) ? n : batch_size;
    double loss_sum = 0.0;
    int64_t correct = 0, counted = 0;
    Tensor bx, by;
    for (int64_t start = 0; start < n; start += batch) {
        const int64_t count = std::min(batch, n - start);
        const Tensor* px = &X;
        const Tensor* py = &y;
        if (count != n) {
            bx = X.slice_rows(start, count);
            by = y.slice_rows(start, count);
            px = &bx;
            py = &by;
        }
        const Tensor& out = forward(*px, false);
        loss_sum += loss_->compute(out, *py, nullptr) * static_cast<double>(count);
        if (accuracy_) {
            auto [c, t] = accuracy_->count(out, *py);
            correct += c;
            counted += t;
        }
    }
    Metrics m;
    m.data_loss = n ? loss_sum / static_cast<double>(n) : 0.0;
    m.regularization_loss = regularization_loss();
    m.loss = m.data_loss + m.regularization_loss;
    m.accuracy = counted ? static_cast<double>(correct) / static_cast<double>(counted) : NAN;
    return m;
}

Tensor Model::predict(const Tensor& X, int64_t batch_size) {
    const int64_t n = X.rows();
    if (batch_size <= 0 || batch_size >= n) return forward(X, false);
    Tensor result;
    for (int64_t start = 0; start < n; start += batch_size) {
        const int64_t count = std::min(batch_size, n - start);
        const Tensor& out = forward(X.slice_rows(start, count), false);
        if (start == 0) {
            Shape s = out.shape();
            s[0] = n;
            result.resize(s);
        }
        std::copy(out.data(), out.data() + out.size(), result.data() + start * out.cols());
    }
    return result;
}

// ---------------------------------------------------------------------------- files

void Model::save(const std::string& path) const {
    json::Value header = json::Value::object();
    header["format"] = "nnp-model";
    header["producer"] = kProducer;
    if (!input_shape_.empty()) header["input_shape"] = shape_json(input_shape_);

    json::Value layers = json::Value::array();
    std::vector<std::pair<std::string, const Tensor*>> tensors;
    for (size_t i = 0; i < layers_.size(); ++i) {
        Layer& l = *layers_[i];
        const std::string base = l.name.empty() ? "layer" + std::to_string(i) : l.name;
        json::Value entry = json::Value::object();
        entry["type"] = l.type();
        if (!l.name.empty()) entry["name"] = l.name;
        if (!inputs_[i].empty() && !(inputs_[i].size() == 1 && inputs_[i][0] == static_cast<int>(i) - 1)) {
            json::Value in = json::Value::array();
            for (int k : inputs_[i]) in.push_back(k);
            entry["inputs"] = in;
        }
        json::Value cfg = l.config();
        for (const std::string& k : cfg.keys()) entry[k] = cfg.at(k);
        for (const Param& p : l.params()) {
            const std::string tname = base + "." + p.name;
            entry[p.name] = tname;
            tensors.emplace_back(tname, p.value);
        }
        layers.push_back(entry);
    }
    header["layers"] = layers;
    if (metadata.is_object() && metadata.size() > 0) header["metadata"] = metadata;
    if (!tokenizer_config.is_null()) header["tokenizer"] = tokenizer_config;
    write_tensor_file(path, header, tensors);
}

namespace {

// "..._pool1d" / "conv1d" -> 1, "...2d" -> 2.
int dims_of(const std::string& type) { return type[type.size() - 2] == '1' ? 1 : 2; }

std::unique_ptr<Layer> make_layer(const json::Value& e, const TensorFile& f) {
    const std::string type = e.at("type").as_string();
    if (type == "dense") {
        Dense::Regularization reg;
        reg.weight_l1 = e.get_number("weight_l1", 0.0);
        reg.weight_l2 = e.get_number("weight_l2", 0.0);
        reg.bias_l1 = e.get_number("bias_l1", 0.0);
        reg.bias_l2 = e.get_number("bias_l2", 0.0);
        auto d = std::make_unique<Dense>(f.tensor(e.at("weight").as_string()), f.tensor(e.at("bias").as_string()), reg);
        if (e.contains("in_features") && e.at("in_features").as_int() != d->in_features())
            throw std::runtime_error("dense: in_features does not match its weight");
        if (e.contains("out_features") && e.at("out_features").as_int() != d->out_features())
            throw std::runtime_error("dense: out_features does not match its weight");
        return d;
    }
    if (type == "relu") return std::make_unique<ReLU>();
    if (type == "leaky_relu") return std::make_unique<LeakyReLU>(static_cast<float>(e.get_number("negative_slope", 0.01)));
    if (type == "sigmoid") return std::make_unique<Sigmoid>();
    if (type == "tanh") return std::make_unique<Tanh>();
    if (type == "softmax") return std::make_unique<Softmax>();
    if (type == "linear") return std::make_unique<Linear>();
    if (type == "dropout") return std::make_unique<Dropout>(static_cast<float>(e.get_number("rate", 0.0)));
    if (type == "flatten")
        return std::make_unique<Flatten>(static_cast<int>(e.get_number("start_dim", 1)), static_cast<int>(e.get_number("end_dim", -1)));
    if (Binary::known(type)) return std::make_unique<Binary>(Binary::parse(type));
    if (type == "affine") return std::make_unique<Affine>(static_cast<float>(e.get_number("scale", 1.0)), static_cast<float>(e.get_number("shift", 0.0)));
    if (type == "concat") return std::make_unique<Concat>(static_cast<int>(e.at("axis").as_int()));
    if (type == "slice") {
        const json::Value* end = e.find("end");
        return std::make_unique<Slice>(static_cast<int>(e.at("axis").as_int()), static_cast<int64_t>(e.get_number("start", 0)),
                                       (end == nullptr || end->is_null()) ? Slice::kEnd : end->as_int(),
                                       static_cast<int64_t>(e.get_number("step", 1)));
    }
    if (type == "reshape") {
        Shape s;
        for (const json::Value& d : e.at("shape").items()) s.push_back(d.as_int());
        return std::make_unique<Reshape>(s);
    }
    if (type == "permute" || type == "mean") {
        std::vector<int> d;
        for (const json::Value& v : e.at("dims").items()) d.push_back(static_cast<int>(v.as_int()));
        if (type == "permute") return std::make_unique<Permute>(d);
        return std::make_unique<ReduceMean>(d, e.get_bool("keepdim", false));
    }
    if (type == "pad") {
        std::vector<std::pair<int64_t, int64_t>> pads;
        for (const json::Value& pr : e.at("pads").items()) pads.emplace_back(pr[0].as_int(), pr[1].as_int());
        return std::make_unique<Pad>(pads, static_cast<float>(e.get_number("value", 0)));
    }
    if (type == "upsample") {
        const std::string mode = e.get_string("mode", "nearest");
        const bool ac = e.get_bool("align_corners", false);
        if (const json::Value* sz = e.find("size")) return std::make_unique<Upsample>(mode, 0, 0, (*sz)[0].as_int(), (*sz)[1].as_int(), ac);
        const json::Value& sf = e.at("scale_factor");
        return std::make_unique<Upsample>(mode, sf[0].as_number(), sf[1].as_number(), 0, 0, ac);
    }
    if (Activation::known(type)) return std::make_unique<Activation>(Activation::parse(type));
    if (type == "last_step") return std::make_unique<LastStep>();

    // Layers whose tensors are filled in by name after construction.
    std::unique_ptr<Layer> l;
    if (type == "conv1d" || type == "conv2d") l = Conv::from_config(type == "conv1d" ? 1 : 2, e);
    else if (type == "max_pool1d" || type == "max_pool2d") return Pool::from_config(dims_of(type), Pool::Mode::Max, e);
    else if (type == "avg_pool1d" || type == "avg_pool2d") return Pool::from_config(dims_of(type), Pool::Mode::Avg, e);
    else if (type == "adaptive_avg_pool1d" || type == "adaptive_avg_pool2d" || type == "adaptive_max_pool1d" || type == "adaptive_max_pool2d") {
        const int dims = dims_of(type);
        const auto mode = type.compare(9, 3, "max") == 0 ? Pool::Mode::Max : Pool::Mode::Avg;
        int64_t oh = 1, ow = 1;
        const json::Value& os = e.at("output_size");
        if (os.is_number()) oh = ow = os.as_int();
        else if (dims == 1 && os.size() == 1) ow = os[0].as_int();
        else if (dims == 2 && os.size() == 2) { oh = os[0].as_int(); ow = os[1].as_int(); }
        else throw std::runtime_error(type + ": bad output_size");
        return std::make_unique<AdaptivePool>(dims, mode, oh, ow);
    }
    else if (type == "constant") {
        Shape s;
        if (const json::Value* sh = e.find("shape")) for (const json::Value& d : sh->items()) s.push_back(d.as_int());
        const Tensor& t = f.tensor(e.at("value").as_string());
        return std::make_unique<Constant>(t);
    }
    else if (type == "bert") l = std::make_unique<Bert>(Bert::config_from_json(e));
    else if (type == "batch_norm") l = std::make_unique<BatchNorm>(e.at("channels").as_int());
    else if (type == "layer_norm") l = std::make_unique<LayerNorm>(e.at("features").as_int(), static_cast<float>(e.get_number("eps", 1e-5)));
    else if (type == "embedding") l = std::make_unique<Embedding>(e.at("num_embeddings").as_int(), e.at("embedding_dim").as_int());
    else if (type == "lstm" || type == "gru" || type == "rnn") l = Recurrent::from_config(type, e);
    else throw std::runtime_error("layer type \"" + type + "\" is not supported by this version of neuralnet");

    for (const Param& p : l->params()) {
        const Tensor& t = f.tensor(e.at(p.name).as_string());
        if (t.shape() != p.value->shape())
            throw std::runtime_error(type + ": tensor " + p.name + " is " + shape_str(t.shape()) + ", expected " + shape_str(p.value->shape()));
        *p.value = t;
    }
    return l;
}

}  // namespace

Model Model::load(const std::string& path) {
    TensorFile f = read_tensor_file(path);
    if (const std::string fmt = f.header.get_string("format", ""); fmt != "nnp-model" && fmt != "glnn-model") throw std::runtime_error("nnp: " + path + " is not a model file");
    Model m;
    const json::Value& layers = f.header.at("layers");
    for (size_t i = 0; i < layers.size(); ++i) {
        try {
            auto l = make_layer(layers[i], f);
            l->name = layers[i].get_string("name", "");
            std::vector<int> in;
            if (const json::Value* iv = layers[i].find("inputs")) {
                for (const json::Value& k : iv->items()) {
                    const int64_t idx = k.as_int();
                    if (idx < -1 || idx >= static_cast<int64_t>(i)) throw std::runtime_error("input " + std::to_string(idx) + " is not an earlier layer");
                    in.push_back(static_cast<int>(idx));
                }
            }
            m.layers_.push_back(std::move(l));
            m.inputs_.push_back(std::move(in));
        } catch (const std::exception& e) {
            throw std::runtime_error("nnp: " + path + ": layer " + std::to_string(i) + ": " + e.what());
        }
    }
    if (const json::Value* s = f.header.find("input_shape")) m.set_input_shape(shape_from_json(*s));
    if (const json::Value* md = f.header.find("metadata")) m.metadata = *md;
    if (const json::Value* tk = f.header.find("tokenizer")) m.tokenizer_config = *tk;
    return m;
}

std::string Model::summary() const {
    std::ostringstream out;
    char line[160];
    std::snprintf(line, sizeof line, "%-4s %-20s %-10s %-20s %10s\n", "#", "type", "name", "output", "params");
    out << line;
    std::vector<Shape> shapes(layers_.size());
    int64_t total = 0;
    const bool graph = !is_chain();
    for (size_t i = 0; i < layers_.size(); ++i) {
        Layer& l = *layers_[i];
        int64_t count = 0;
        for (const Param& p : l.params()) count += p.value->size();
        total += count;
        std::string out_shape = "?", from;
        if (!input_shape_.empty()) {
            std::vector<Shape> in;
            if (inputs_[i].empty()) in.push_back(i == 0 ? input_shape_ : shapes[i - 1]);
            else for (int k : inputs_[i]) in.push_back(k < 0 ? input_shape_ : shapes[static_cast<size_t>(k)]);
            shapes[i] = l.output_shape_multi(in);
            out_shape = shape_str(shapes[i]);
        }
        if (graph && !inputs_[i].empty()) {
            from = " <- ";
            for (size_t k = 0; k < inputs_[i].size(); ++k) from += (k ? "," : "") + (inputs_[i][k] < 0 ? std::string("input") : std::to_string(inputs_[i][k]));
        }
        std::snprintf(line, sizeof line, "%-4zu %-20s %-10s %-20s %10lld%s\n", i, l.type().c_str(), l.name.c_str(),
                      out_shape.c_str(), static_cast<long long>(count), from.c_str());
        out << line;
    }
    out << "input " << (input_shape_.empty() ? std::string("(not set)") : shape_str(input_shape_)) << ", " << total
        << " parameters (" << (total * 4 / 1024) << " KB)\n";
    return out.str();
}

}  // namespace nn
