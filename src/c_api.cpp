// C interface (include/neuralnet/c_api.h): what PHP's FFI calls. Every function catches
// exceptions and turns them into nn_last_error(), so nothing C++ leaks across the boundary.
#include "neuralnet/c_api.h"
#include "neuralnet/neuralnet.h"

#include <cmath>
#include <exception>
#include <memory>
#include <string>
#include <vector>

using namespace nn;

namespace {

thread_local std::string tl_error;

double round_to(double v, double step) { return std::round(v / step) * step; }

}  // namespace

struct nn_model {
    Model model;
    std::unique_ptr<TextEncoder> encoder;        // text models
    std::unique_ptr<Detector> detector;          // made on first use
    std::unique_ptr<ImageClassifier> classifier;
    std::unique_ptr<TextLineReader> reader;
    std::unique_ptr<TextLineDetector> lines;
    Tensor output;                               // last nn_predict / nn_text result
    std::string text;                            // last JSON result
};

namespace {

template <class F>
auto guard(F&& f, decltype(f()) on_error) -> decltype(f()) {
    try {
        tl_error.clear();
        return f();
    } catch (const std::exception& e) {
        tl_error = e.what();
    } catch (...) {
        tl_error = "unknown error";
    }
    return on_error;
}

const float* finish_tensor(nn_model* m, int64_t* out_shape, int* out_ndim) {
    const Shape& s = m->output.shape();
    if (s.size() > 8) throw std::runtime_error("output has more than 8 dimensions");
    for (size_t i = 0; i < s.size(); ++i) out_shape[i] = s[i];
    *out_ndim = static_cast<int>(s.size());
    return m->output.data();
}

const char* finish_json(nn_model* m, const json::Value& v) {
    m->text = v.dump();
    return m->text.c_str();
}

void need(const void* p, const char* what) {
    if (!p) throw std::invalid_argument(std::string(what) + " is NULL");
}

Tensor make_tensor(const float* data, const int64_t* shape, int ndim, const char* what) {
    need(data, what);
    need(shape, what);
    if (ndim < 1 || ndim > 8) throw std::invalid_argument(std::string(what) + " must have 1 to 8 dimensions");
    Shape s(shape, shape + ndim);
    const int64_t n = shape_size(s);
    if (n < 0) throw std::invalid_argument(std::string(what) + " shape has a negative size");
    return Tensor(s, std::vector<float>(data, data + n));
}

json::Value metrics_json(const Metrics& m) {
    json::Value o = json::Value::object();
    o["loss"] = m.loss;
    o["data_loss"] = m.data_loss;
    o["regularization_loss"] = m.regularization_loss;
    o["accuracy"] = std::isnan(m.accuracy) ? json::Value() : json::Value(m.accuracy);
    return o;
}

std::unique_ptr<Loss> make_loss(const std::string& t) {
    if (t == "categorical_crossentropy") return std::make_unique<CategoricalCrossentropy>();
    if (t == "binary_crossentropy") return std::make_unique<BinaryCrossentropy>();
    if (t == "mean_squared_error" || t == "mse") return std::make_unique<MeanSquaredError>();
    if (t == "mean_absolute_error" || t == "mae") return std::make_unique<MeanAbsoluteError>();
    throw std::invalid_argument("unknown loss \"" + t + "\"");
}

std::unique_ptr<Optimizer> make_optimizer(const json::Value& o) {
    const std::string t = o.get_string("type", "adam");
    const double lr = o.get_number("learning_rate", t == "sgd" || t == "adagrad" ? 1.0 : 0.001);
    const double decay = o.get_number("decay", 0.0), eps = o.get_number("epsilon", 1e-7);
    if (!(lr > 0.0) || decay < 0.0) throw std::invalid_argument("optimizer: learning_rate must be > 0 and decay >= 0");
    if (t == "sgd") return std::make_unique<SGD>(lr, decay, o.get_number("momentum", 0.0));
    if (t == "adagrad") return std::make_unique<Adagrad>(lr, decay, eps);
    if (t == "rmsprop") return std::make_unique<RMSprop>(lr, decay, eps, o.get_number("rho", 0.9));
    if (t == "adam" || t == "adamw")
        return std::make_unique<Adam>(lr, decay, eps, o.get_number("beta_1", 0.9), o.get_number("beta_2", 0.999),
                                      o.get_number("weight_decay", t == "adamw" ? 0.01 : 0.0));
    throw std::invalid_argument("unknown optimizer \"" + t + "\"");
}

std::unique_ptr<Accuracy> make_accuracy(const json::Value& a) {
    if (a.is_null()) return nullptr;
    const std::string t = a.as_string();
    if (t == "categorical") return std::make_unique<CategoricalAccuracy>();
    if (t == "binary") return std::make_unique<BinaryAccuracy>();
    if (t == "regression") return std::make_unique<RegressionAccuracy>();
    throw std::invalid_argument("unknown accuracy \"" + t + "\"");
}

}  // namespace

extern "C" {

const char* nn_version(void) { return NEURALNET_VERSION; }

const char* nn_last_error(void) { return tl_error.c_str(); }

void nn_set_threads(int threads) {
    guard([&] {
        if (threads > 0) ThreadPool::set_global_threads(static_cast<size_t>(threads));
        return 0;
    }, 0);
}

nn_model* nn_load(const char* path) {
    return guard([&]() -> nn_model* {
        need(path, "path");
        auto m = std::make_unique<nn_model>();
        m->model = Model::load(path);
        if (!m->model.tokenizer_config.is_null()) m->encoder = make_text_encoder(m->model.tokenizer_config);
        return m.release();
    }, nullptr);
}

void nn_free(nn_model* model) { delete model; }

const char* nn_info(nn_model* m) {
    return guard([&]() -> const char* {
        need(m, "model");
        json::Value o = json::Value::object(), shape = json::Value::array();
        for (int64_t d : m->model.input_shape()) shape.push_back(d);
        o["input_shape"] = shape;
        o["metadata"] = m->model.metadata;
        o["tokenizer"] = m->model.tokenizer_config.is_null()
                             ? json::Value()
                             : json::Value(m->model.tokenizer_config.get_string("type", "wordpiece"));
        o["layers"] = static_cast<int64_t>(m->model.size());
        o["parameters"] = m->model.parameter_count();
        return finish_json(m, o);
    }, nullptr);
}

const float* nn_predict(nn_model* m, const float* input, const int64_t* shape, int ndim, int64_t* out_shape, int* out_ndim) {
    return guard([&]() -> const float* {
        need(m, "model"); need(input, "input"); need(shape, "shape"); need(out_shape, "out_shape"); need(out_ndim, "out_ndim");
        if (ndim < 1 || ndim > 8) throw std::invalid_argument("input must have 1 to 8 dimensions");
        Shape s(shape, shape + ndim);
        const int64_t n = shape_size(s);
        if (n < 0) throw std::invalid_argument("input shape has a negative size");
        Tensor x(s, std::vector<float>(input, input + n));
        m->output = m->model.predict(x);
        return finish_tensor(m, out_shape, out_ndim);
    }, nullptr);
}

const float* nn_text(nn_model* m, const char* texts, const int64_t* lengths, int count, int64_t* out_shape, int* out_ndim) {
    return guard([&]() -> const float* {
        need(m, "model"); need(lengths, "lengths"); need(out_shape, "out_shape"); need(out_ndim, "out_ndim");
        if (!m->encoder) throw std::runtime_error("model has no tokenizer (not a text model)");
        if (count < 1) throw std::invalid_argument("need at least one text");
        std::vector<std::string> list;
        list.reserve(static_cast<size_t>(count));
        const char* p = texts;
        for (int i = 0; i < count; ++i) {
            if (lengths[i] < 0) throw std::invalid_argument("negative text length");
            if (lengths[i] > 0) need(p, "texts");
            list.emplace_back(p ? p : "", static_cast<size_t>(lengths[i]));
            if (p) p += lengths[i];
        }
        m->output = m->model.predict(m->encoder->encode_batch(list));
        return finish_tensor(m, out_shape, out_ndim);
    }, nullptr);
}

const char* nn_tokenize(nn_model* m, const char* text, int64_t length) {
    return guard([&]() -> const char* {
        need(m, "model");
        if (!m->encoder) throw std::runtime_error("model has no tokenizer (not a text model)");
        if (length > 0) need(text, "text");
        json::Value ids = json::Value::array();
        for (int64_t id : m->encoder->encode(std::string(text ? text : "", static_cast<size_t>(std::max<int64_t>(0, length)))))
            ids.push_back(id);
        return finish_json(m, ids);
    }, nullptr);
}

const char* nn_detect(nn_model* m, const char* image, size_t size, float conf, float iou) {
    return guard([&]() -> const char* {
        need(m, "model"); need(image, "image");
        if (!m->detector) m->detector = std::make_unique<Detector>(m->model);
        Detector& det = *m->detector;
        const float conf0 = det.conf, iou0 = det.iou;
        if (conf > 0) det.conf = conf;
        if (iou > 0) det.iou = iou;
        std::vector<Detection> dets;
        try {
            dets = det.detect(load_image_from_memory(reinterpret_cast<const uint8_t*>(image), size));
        } catch (...) {
            det.conf = conf0; det.iou = iou0;
            throw;
        }
        det.conf = conf0; det.iou = iou0;
        json::Value list = json::Value::array();
        for (const Detection& d : dets) {
            json::Value o = json::Value::object();
            o["label"] = d.cls < static_cast<int64_t>(det.labels.size()) ? det.labels[static_cast<size_t>(d.cls)] : std::to_string(d.cls);
            o["score"] = round_to(d.score, 1e-4);
            json::Value box = json::Value::array();
            for (float v : {d.x1, d.y1, d.x2, d.y2}) box.push_back(round_to(v, 0.1));
            o["box"] = box;
            if (!d.keypoints.empty()) {
                json::Value kps = json::Value::object();
                for (size_t k = 0; k + 1 < d.keypoints.size(); k += 2) {
                    json::Value pt = json::Value::array();
                    pt.push_back(round_to(d.keypoints[k], 0.1));
                    pt.push_back(round_to(d.keypoints[k + 1], 0.1));
                    const size_t i = k / 2;
                    kps[i < det.keypoint_names.size() ? det.keypoint_names[i] : std::to_string(i)] = pt;
                }
                o["keypoints"] = kps;
            }
            list.push_back(o);
        }
        return finish_json(m, list);
    }, nullptr);
}

const char* nn_classify(nn_model* m, const char* image, size_t size, int top_k) {
    return guard([&]() -> const char* {
        need(m, "model"); need(image, "image");
        if (!m->classifier) m->classifier = std::make_unique<ImageClassifier>(m->model);
        ImageClassifier& clf = *m->classifier;
        json::Value list = json::Value::array();
        for (const Classification& c : clf.classify(load_image_from_memory(reinterpret_cast<const uint8_t*>(image), size), static_cast<size_t>(std::max(1, top_k)))) {
            json::Value e = json::Value::object();
            e["label"] = c.cls < static_cast<int64_t>(clf.labels.size()) ? clf.labels[static_cast<size_t>(c.cls)] : std::to_string(c.cls);
            e["score"] = round_to(c.score, 1e-4);
            list.push_back(e);
        }
        return finish_json(m, list);
    }, nullptr);
}

const char* nn_ocr(nn_model* m, const char* image, size_t size) {
    return guard([&]() -> const char* {
        need(m, "model"); need(image, "image");
        if (!m->reader) m->reader = std::make_unique<TextLineReader>(m->model);
        OcrResult r = m->reader->read(load_image_from_memory(reinterpret_cast<const uint8_t*>(image), size));
        json::Value o = json::Value::object();
        o["text"] = r.text;
        o["confidence"] = round_to(r.confidence, 1e-4);
        return finish_json(m, o);
    }, nullptr);
}

const char* nn_text_lines(nn_model* m, const char* image, size_t size) {
    return guard([&]() -> const char* {
        need(m, "model"); need(image, "image");
        if (!m->lines) m->lines = std::make_unique<TextLineDetector>(m->model);
        json::Value list = json::Value::array();
        for (const TextLine& l : m->lines->detect(load_image_from_memory(reinterpret_cast<const uint8_t*>(image), size))) {
            json::Value o = json::Value::object(), box = json::Value::array();
            for (float v : {l.x1, l.y1, l.x2, l.y2}) box.push_back(round_to(v, 0.1));
            o["box"] = box;
            o["score"] = round_to(l.score, 1e-4);
            list.push_back(o);
        }
        return finish_json(m, list);
    }, nullptr);
}

int nn_compile(nn_model* m, const char* spec_json) {
    return guard([&] {
        need(m, "model"); need(spec_json, "spec");
        json::Value spec = json::Value::parse(spec_json);
        m->model.set(make_loss(spec.get_string("loss", "categorical_crossentropy")),
                     make_optimizer(spec.contains("optimizer") ? spec.at("optimizer") : json::Value::object()),
                     make_accuracy(spec.contains("accuracy") ? spec.at("accuracy") : json::Value()));
        return 0;
    }, -1);
}

void nn_set_seed(uint64_t seed) { set_seed(seed); }

const char* nn_train_epoch(nn_model* m, const float* x, const int64_t* xshape, int xndim, const float* y, const int64_t* yshape,
                           int yndim, const int64_t* order, int64_t batch) {
    return guard([&]() -> const char* {
        need(m, "model");
        Tensor X = make_tensor(x, xshape, xndim, "x");
        Tensor Y = make_tensor(y, yshape, yndim, "y");
        std::vector<int64_t> ord;
        if (order) ord.assign(order, order + X.rows());
        return finish_json(m, metrics_json(m->model.train_epoch(X, Y, ord, batch)));
    }, nullptr);
}

const char* nn_evaluate(nn_model* m, const float* x, const int64_t* xshape, int xndim, const float* y, const int64_t* yshape,
                        int yndim, int64_t batch) {
    return guard([&]() -> const char* {
        need(m, "model");
        Tensor X = make_tensor(x, xshape, xndim, "x");
        Tensor Y = make_tensor(y, yshape, yndim, "y");
        return finish_json(m, metrics_json(m->model.evaluate(X, Y, batch)));
    }, nullptr);
}

int nn_save(nn_model* m, const char* path) {
    return guard([&] {
        need(m, "model"); need(path, "path");
        m->model.save(path);
        return 0;
    }, -1);
}

}  // extern "C"
