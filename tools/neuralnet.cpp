// neuralnet command-line tool.
//   neuralnet info    MODEL.nnp                       layers, shapes, parameter count, metadata
//   neuralnet check   MODEL.nnp TEST.nnp [--tol X]    run a test-vector file; exit 1 if outputs differ
//   neuralnet predict MODEL.nnp [--batch N]           read rows of numbers (CSV or spaces) from stdin, print outputs
//   neuralnet bench   MODEL.nnp [--batch N] [--iters K] [--threads T] [--len L] [--size S]
//   neuralnet text    MODEL.nnp                       text model: one line of text per row on stdin, prints outputs
//   neuralnet detect  MODEL.nnp IMAGE... [--conf C] [--iou I]   prints one JSON line per box
//   neuralnet ocr     MODEL.nnp IMAGE...                       reads one line of text per image
//   neuralnet lines   MODEL.nnp IMAGE... [--ocr OCR.nnp]       finds text lines (and reads them with --ocr)
//   neuralnet classify MODEL.nnp IMAGE... [--top 5]            image classifiers: top labels per image
//
// Inputs whose shape has an unknown size besides the batch (e.g. sequence length) get it from
// the row length in predict, and from --len (default 16) in bench.
#include "neuralnet/neuralnet.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <array>
#include <memory>
#include <string>
#include <vector>

using namespace nn;

namespace {

int usage() {
    std::fprintf(stderr,
                 "neuralnet " NEURALNET_VERSION "\n"
                 "usage:\n"
                 "  neuralnet info    MODEL.nnp\n"
                 "  neuralnet check   MODEL.nnp TEST.nnp [--tol 1e-4]\n"
                 "  neuralnet predict MODEL.nnp [--batch 256]   (rows of numbers on stdin)\n"
                 "  neuralnet bench   MODEL.nnp [--batch 1] [--iters 200] [--threads N] [--len 16] [--size 224]\n"
                 "  neuralnet text    MODEL.nnp                (lines of text on stdin)\n"
                 "  neuralnet detect  MODEL.nnp IMAGE... [--conf 0.3] [--iou 0.5]\n"
                 "  neuralnet ocr     MODEL.nnp IMAGE...       (one text line per image)\n"
                 "  neuralnet lines   MODEL.nnp IMAGE... [--ocr OCR.nnp]   (find text lines; read them with --ocr)\n"
                 "  neuralnet classify MODEL.nnp IMAGE... [--top 5]\n");
    return 2;
}

const char* option(int argc, char** argv, const char* name, const char* fallback) {
    for (int i = 3; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
    return fallback;
}

// Input shape for `rows` samples of `width` values each. One unknown size besides the batch is
// worked out from the width (e.g. sequence length); `fill` is used when width is unknown (-1).
Shape input_shape_for(const Model& m, int64_t rows, int64_t width, int64_t fill) {
    Shape s = m.input_shape().size() >= 2 ? m.input_shape() : Shape{-1, width};
    s[0] = rows;
    int64_t known = 1, unknown = 0;
    for (size_t i = 1; i < s.size(); ++i) {
        if (s[i] < 0) ++unknown;
        else known *= s[i];
    }
    if (width < 0) {
        for (size_t i = 1; i < s.size(); ++i) if (s[i] < 0) s[i] = fill;
        return s;
    }
    if (unknown > 1) throw std::runtime_error("model input " + shape_str(m.input_shape()) + " has more than one unknown size");
    if (unknown == 0 && known != width)
        throw std::runtime_error("model expects " + std::to_string(known) + " values per row, got " + std::to_string(width));
    if (unknown == 1) {
        if (width % known) throw std::runtime_error("rows of " + std::to_string(width) + " values don't fit input " + shape_str(m.input_shape()));
        for (size_t i = 1; i < s.size(); ++i) if (s[i] < 0) s[i] = width / known;
    }
    return s;
}

int cmd_info(const std::string& path) {
    Model m = Model::load(path);
    std::printf("%s\n%s", path.c_str(), m.summary().c_str());
    if (m.metadata.is_object() && m.metadata.size() > 0) std::printf("metadata %s\n", m.metadata.dump(2).c_str());
    return 0;
}

struct Diff {
    double max_abs = 0.0, max_rel = 0.0;
    int64_t worst = 0;
};

Diff compare(const Tensor& out, const Tensor& expected) {
    Diff d;
    for (int64_t i = 0; i < out.size(); ++i) {
        double x = std::fabs(static_cast<double>(out[i]) - expected[i]);
        if (!(x <= d.max_abs)) { d.max_abs = x; d.worst = i; }   // also catches NaN
        d.max_rel = std::max(d.max_rel, x / std::max(1e-6, std::fabs(static_cast<double>(expected[i]))));
    }
    return d;
}

std::string dir_of(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? std::string() : path.substr(0, slash + 1);
}

int cmd_check(const std::string& model_path, const std::string& test_path, double tol_override) {
    Model m = Model::load(model_path);
    TensorFile t = read_tensor_file(test_path);
    if (const std::string fmt = t.header.get_string("format", ""); fmt != "nnp-test" && fmt != "glnn-test") throw std::runtime_error(test_path + " is not a test-vector file");
    const double tol = tol_override > 0 ? tol_override : t.header.get_number("tolerance", 1e-4);
    const std::string kind = t.header.get_string("kind", "model");

    if (kind == "ocr") {   // image files -> text, as Python read them
        TextLineReader reader(m);
        const json::Value& images = t.header.at("images");
        const json::Value& texts = t.header.at("expected_texts");
        const double ctol = t.header.get_number("confidence_tolerance", 1e-3);
        int bad = 0;
        double worst = 0.0;
        for (size_t i = 0; i < images.size(); ++i) {
            OcrResult r = reader.read(load_image(dir_of(test_path) + images[i].as_string()));
            const double want_conf = t.header.at("expected_confidence")[i].as_number();
            worst = std::max(worst, std::fabs(r.confidence - want_conf));
            if (r.text != texts[i].as_string()) {
                ++bad;
                std::printf("  %s: got \"%s\", Python read \"%s\"\n", images[i].as_string().c_str(), r.text.c_str(), texts[i].as_string().c_str());
            }
        }
        const bool pass = bad == 0 && worst <= ctol;
        std::printf("%s: %zu images, %d texts differ from Python, max confidence diff %.3g (tolerance %.3g)\n", pass ? "PASS" : "FAIL",
                    images.size(), bad, worst, ctol);
        return pass ? 0 : 1;
    }

    if (kind == "textlines") {   // image files -> line boxes, as Python found them
        TextLineDetector det(m);
        const json::Value& images = t.header.at("images");
        const json::Value& want = t.header.at("expected_boxes");
        const double btol = t.header.get_number("box_tolerance", 0.5), stol = t.header.get_number("score_tolerance", 1e-3);
        int bad = 0;
        double worst_box = 0.0, worst_score = 0.0;
        for (size_t i = 0; i < images.size(); ++i) {
            std::vector<TextLine> got = det.detect(load_image(dir_of(test_path) + images[i].as_string()));
            const json::Value& w = want[i];
            if (got.size() != w.size()) {
                ++bad;
                std::printf("  %s: found %zu lines, Python found %zu\n", images[i].as_string().c_str(), got.size(), w.size());
                continue;
            }
            for (size_t k = 0; k < got.size(); ++k) {
                const float g[5] = {got[k].x1, got[k].y1, got[k].x2, got[k].y2, got[k].score};
                for (int c = 0; c < 4; ++c) worst_box = std::max(worst_box, std::fabs(g[c] - w[k][c].as_number()));
                worst_score = std::max(worst_score, std::fabs(g[4] - w[k][4].as_number()));
            }
        }
        const bool pass = bad == 0 && worst_box <= btol && worst_score <= stol;
        std::printf("%s: %zu images, %d line counts differ from Python, max box diff %.3g px (tolerance %.3g), max score diff %.3g\n",
                    pass ? "PASS" : "FAIL", images.size(), bad, worst_box, btol, worst_score);
        return pass ? 0 : 1;
    }

    if (kind == "preprocess") {   // image file -> model input tensor
        const json::Value* det = m.metadata.find("detection");
        if (!det) det = m.metadata.find("classify");
        if (!det) det = m.metadata.find("textlines");
        if (!det) throw std::runtime_error("model has no detection/classify settings");
        Image img = load_image(dir_of(test_path) + t.header.at("image").as_string());
        Tensor got = preprocess(img, Preprocess::from_json(det->at("preprocess")));
        const Tensor& want = t.tensor("expected");
        if (got.shape() != want.shape()) {
            std::printf("FAIL: preprocessed %s, expected %s\n", shape_str(got.shape()).c_str(), shape_str(want.shape()).c_str());
            return 1;
        }
        Diff d = compare(got, want);
        const bool pass = d.max_abs <= tol;
        std::printf("%s: image %lldx%lld -> %s, max abs diff %.3g (tolerance %.3g)\n", pass ? "PASS" : "FAIL",
                    static_cast<long long>(img.width), static_cast<long long>(img.height), shape_str(got.shape()).c_str(), d.max_abs, tol);
        return pass ? 0 : 1;
    }

    Tensor input;
    if (const json::Value* texts = t.header.find("texts")) {   // text model: tokenize in C++ first
        if (m.tokenizer_config.is_null()) throw std::runtime_error("test has texts but the model has no tokenizer");
        auto tok = make_text_encoder(m.tokenizer_config);
        std::vector<std::string> lines;
        for (const json::Value& v : texts->items()) lines.push_back(v.as_string());
        input = tok->encode_batch(lines);
        if (t.tensors.count("expected_ids")) {
            const Tensor& want = t.tensor("expected_ids");
            int64_t bad = -1;
            if (input.shape() != want.shape()) bad = 0;
            else for (int64_t i = 0; i < input.size() && bad < 0; ++i) if (input[i] != want[i]) bad = i;
            if (bad >= 0) {
                std::printf("FAIL: token ids differ from Python");
                if (input.shape() == want.shape()) {
                    const int64_t row = bad / input.dim(1);
                    std::printf(" for text %lld (\"%s\") at token %lld: got %g, expected %g", static_cast<long long>(row),
                                lines[static_cast<size_t>(row)].c_str(), static_cast<long long>(bad % input.dim(1)), input[bad], want[bad]);
                } else {
                    std::printf(": got %s, expected %s", shape_str(input.shape()).c_str(), shape_str(want.shape()).c_str());
                }
                std::printf("\n");
                return 1;
            }
            std::printf("  tokens: %lld texts, ids identical to Python (%s)\n", static_cast<long long>(lines.size()), shape_str(input.shape()).c_str());
        }
    } else {
        input = t.tensor(t.header.get_string("input", "input"));
    }

    const auto t0 = std::chrono::steady_clock::now();
    Tensor out = m.predict(input);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const std::string expected_name = kind == "detections" ? "expected_output" : t.header.get_string("expected", "expected");
    const Tensor& expected = t.tensor(expected_name);
    if (out.size() != expected.size()) {
        std::printf("FAIL: output %s, expected %s\n", shape_str(out.shape()).c_str(), shape_str(expected.shape()).c_str());
        return 1;
    }
    Diff d = compare(out, expected);
    int64_t argmax_agree = 0;
    const int64_t width = out.dim(-1), rows = out.size() / std::max<int64_t>(1, width);
    for (int64_t r = 0; r < rows; ++r) {
        Eigen::Index a, b;
        ConstMatMap(out.data(), rows, width).row(r).maxCoeff(&a);
        ConstMatMap(expected.data(), rows, width).row(r).maxCoeff(&b);
        argmax_agree += (a == b);
    }
    bool pass = d.max_abs <= tol;
    std::printf("%s: %lld samples, output %s, max abs diff %.3g (tolerance %.3g), max rel diff %.3g, "
                "same top output %lld/%lld, %.2f ms\n",
                pass ? "PASS" : "FAIL", static_cast<long long>(input.dim(0)), shape_str(out.shape()).c_str(), d.max_abs, tol,
                d.max_rel, static_cast<long long>(argmax_agree), static_cast<long long>(rows), ms);
    if (!pass) std::printf("  worst at element %lld: got %.9g, expected %.9g\n", static_cast<long long>(d.worst), out[d.worst], expected[d.worst]);

    if (kind == "detections") {   // boxes after scoring + NMS must match Python's
        const float conf = static_cast<float>(t.header.get_number("conf", 0.3)), iou = static_cast<float>(t.header.get_number("iou", 0.5));
        const double box_tol = t.header.get_number("box_tolerance", 1e-2);
        const int64_t nkp = static_cast<int64_t>(t.header.get_number("keypoints", 0));
        const auto dets = decode_detections(out, conf, iou, static_cast<size_t>(t.header.get_number("max_det", 300)), nkp);
        // [K, 7 + 2 * keypoints]: image, x1, y1, x2, y2, score, class, keypoint x, y...
        const Tensor& want = t.tensor("expected_detections");
        std::vector<std::vector<float>> got;
        for (size_t n = 0; n < dets.size(); ++n)
            for (const Detection& e : dets[n]) {
                std::vector<float> row{static_cast<float>(n), e.x1, e.y1, e.x2, e.y2, e.score, static_cast<float>(e.cls)};
                row.insert(row.end(), e.keypoints.begin(), e.keypoints.end());
                got.push_back(row);
            }
        const int64_t det_width = 7 + 2 * nkp;
        bool same = static_cast<int64_t>(got.size()) == want.dim(0) && (want.dim(0) == 0 || want.dim(1) == det_width);
        double worst = 0.0;
        for (size_t k = 0; same && k < got.size(); ++k) {
            const int64_t r = static_cast<int64_t>(k);
            if (got[k][0] != want.at(r, 0) || got[k][6] != want.at(r, 6)) same = false;
            for (int64_t c = 1; c < det_width; ++c) {
                if (c == 6) continue;
                worst = std::max(worst, std::fabs(static_cast<double>(got[k][static_cast<size_t>(c)]) - want.at(r, c)));
            }
        }
        same = same && worst <= box_tol;
        std::printf("  %s: %zu boxes after NMS (Python: %lld), max coordinate/score diff %.3g (tolerance %.3g)\n", same ? "PASS" : "FAIL",
                    got.size(), static_cast<long long>(want.dim(0)), worst, box_tol);
        pass = pass && same;
    }
    return pass ? 0 : 1;
}

int cmd_text(const std::string& path, int64_t batch) {
    Model m = Model::load(path);
    if (m.tokenizer_config.is_null()) throw std::runtime_error("model has no tokenizer (not a text model)");
    auto tok = make_text_encoder(m.tokenizer_config);
    std::string line;
    std::vector<std::string> lines;
    auto run = [&] {
        if (lines.empty()) return;
        Tensor out = m.predict(tok->encode_batch(lines));
        const int64_t width = out.size() / out.dim(0);
        for (int64_t r = 0; r < out.dim(0); ++r) {
            for (int64_t c = 0; c < width; ++c) std::printf(c ? ",%.7g" : "%.7g", out[r * width + c]);
            std::printf("\n");
        }
        lines.clear();
    };
    while (std::getline(std::cin, line)) {
        lines.push_back(line);
        if (static_cast<int64_t>(lines.size()) >= batch) run();
    }
    run();
    return 0;
}

int cmd_detect(const std::string& path, const std::vector<std::string>& images, double conf, double iou) {
    Detector det(Model::load(path));
    if (conf > 0) det.conf = static_cast<float>(conf);
    if (iou > 0) det.iou = static_cast<float>(iou);
    for (const std::string& file : images) {
        const auto t0 = std::chrono::steady_clock::now();
        Image img = load_image(file);
        std::vector<Detection> dets = det.detect(img);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        for (const Detection& d : dets) {
            json::Value o = json::Value::object();
            o["image"] = file;
            o["label"] = d.cls < static_cast<int64_t>(det.labels.size()) ? det.labels[static_cast<size_t>(d.cls)] : std::to_string(d.cls);
            o["score"] = std::round(d.score * 10000.0) / 10000.0;
            json::Value box = json::Value::array();
            for (float v : {d.x1, d.y1, d.x2, d.y2}) box.push_back(std::round(v * 10.0) / 10.0);
            o["box"] = box;
            if (!d.keypoints.empty()) {
                json::Value kps = json::Value::object();
                for (size_t k = 0; k + 1 < d.keypoints.size(); k += 2) {
                    json::Value pt = json::Value::array();
                    pt.push_back(std::round(d.keypoints[k] * 10.0) / 10.0);
                    pt.push_back(std::round(d.keypoints[k + 1] * 10.0) / 10.0);
                    const size_t i = k / 2;
                    kps[i < det.keypoint_names.size() ? det.keypoint_names[i] : std::to_string(i)] = pt;
                }
                o["keypoints"] = kps;
            }
            std::printf("%s\n", o.dump().c_str());
        }
        std::fprintf(stderr, "%s: %zu boxes, %.1f ms\n", file.c_str(), dets.size(), ms);
    }
    return 0;
}

int cmd_ocr(const std::string& path, const std::vector<std::string>& images) {
    TextLineReader reader(Model::load(path));
    for (const std::string& file : images) {
        OcrResult r = reader.read(load_image(file));
        json::Value o = json::Value::object();
        o["image"] = file;
        o["text"] = r.text;
        o["confidence"] = std::round(r.confidence * 10000.0) / 10000.0;
        std::printf("%s\n", o.dump().c_str());
    }
    return 0;
}

int cmd_lines(const std::string& path, const std::vector<std::string>& images, const std::string& ocr_path) {
    TextLineDetector det(Model::load(path));
    std::unique_ptr<TextLineReader> reader;
    if (!ocr_path.empty()) reader = std::make_unique<TextLineReader>(Model::load(ocr_path));
    for (const std::string& file : images) {
        Image img = load_image(file);
        json::Value o = json::Value::object(), list = json::Value::array();
        o["image"] = file;
        for (const TextLine& l : det.detect(img)) {
            json::Value e = json::Value::object(), box = json::Value::array();
            for (float v : {l.x1, l.y1, l.x2, l.y2}) box.push_back(std::round(v * 10.0) / 10.0);
            e["box"] = box;
            e["score"] = std::round(l.score * 10000.0) / 10000.0;
            if (reader) {
                OcrResult r = reader->read(crop_image(img, l.x1, l.y1, l.x2, l.y2));
                e["text"] = r.text;
                e["confidence"] = std::round(r.confidence * 10000.0) / 10000.0;
            }
            list.push_back(e);
        }
        o["lines"] = list;
        std::printf("%s\n", o.dump().c_str());
    }
    return 0;
}

int cmd_classify(const std::string& path, const std::vector<std::string>& images, size_t top) {
    ImageClassifier clf(Model::load(path));
    for (const std::string& file : images) {
        json::Value o = json::Value::object(), list = json::Value::array();
        o["image"] = file;
        for (const Classification& c : clf.classify(load_image(file), top)) {
            json::Value e = json::Value::object();
            e["label"] = c.cls < static_cast<int64_t>(clf.labels.size()) ? clf.labels[static_cast<size_t>(c.cls)] : std::to_string(c.cls);
            e["score"] = std::round(c.score * 10000.0) / 10000.0;
            list.push_back(e);
        }
        o["top"] = list;
        std::printf("%s\n", o.dump().c_str());
    }
    return 0;
}

int cmd_predict(const std::string& path, int64_t batch) {
    Model m = Model::load(path);
    std::vector<float> values;
    int64_t rows = 0, width = -1;
    std::string line;
    while (std::getline(std::cin, line)) {
        for (char& c : line) if (c == ',' || c == ';' || c == '\t') c = ' ';
        std::istringstream in(line);
        int64_t count = 0;
        float v;
        while (in >> v) { values.push_back(v); ++count; }
        if (count == 0) continue;
        if (width < 0) width = count;
        if (count != width) throw std::runtime_error("row " + std::to_string(rows + 1) + " has " + std::to_string(count) + " values, expected " + std::to_string(width));
        ++rows;
    }
    if (rows == 0) return 0;
    Tensor X(input_shape_for(m, rows, width, 0), std::move(values));
    Tensor out = m.predict(X, batch);
    // One line per sample: everything the model outputs for it, flattened.
    for (int64_t r = 0; r < out.rows(); ++r) {
        for (int64_t c = 0; c < out.cols(); ++c) std::printf(c ? ",%.7g" : "%.7g", out.at(r, c));
        std::printf("\n");
    }
    return 0;
}

int cmd_bench(const std::string& path, int64_t batch, int iters, int threads, int64_t len, int64_t size) {
    if (threads > 0) ThreadPool::set_global_threads(static_cast<size_t>(threads));
    Model m = Model::load(path);
    if (m.input_shape().size() < 2) throw std::runtime_error("model has no input_shape; cannot make bench input");
    // Unknown sizes: images (4-D input) get --size, sequences get --len.
    Shape shape = input_shape_for(m, batch, -1, m.input_shape().size() == 4 ? size : len);
    Tensor X(shape);
    int64_t vocab = 0;
    if (m.size() > 0 && m.layer(0).type() == "embedding") vocab = dynamic_cast<const Embedding&>(m.layer(0)).num_embeddings();
    if (m.size() > 0 && m.layer(0).type() == "bert") vocab = dynamic_cast<const Bert&>(m.layer(0)).cfg.vocab_size;
    if (vocab > 0) {   // token ids (for bert: avoid the low ids, which hold padding and special tokens)
        std::uniform_int_distribution<int64_t> ids(vocab > 2000 ? 1000 : 0, vocab - 1);
        for (int64_t i = 0; i < X.size(); ++i) X[i] = static_cast<float>(ids(rng()));
    } else {
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (int64_t i = 0; i < X.size(); ++i) X[i] = dist(rng());
    }
    for (int i = 0; i < 5; ++i) m.forward(X, false);  // warm-up
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) m.forward(X, false);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("input %s, %d iters, %zu threads: %.3f ms per batch, %.0f samples/s\n", shape_str(shape).c_str(), iters,
                ThreadPool::global().concurrency(), 1000.0 * s / iters, static_cast<double>(batch) * iters / s);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) return usage();
    const std::string cmd = argv[1], model = argv[2];
    try {
        if (cmd == "info") return cmd_info(model);
        if (cmd == "check") {
            if (argc < 4) return usage();
            return cmd_check(model, argv[3], std::atof(option(argc, argv, "--tol", "0")));
        }
        if (cmd == "predict") return cmd_predict(model, std::atoll(option(argc, argv, "--batch", "256")));
        if (cmd == "text") return cmd_text(model, std::max(1LL, std::atoll(option(argc, argv, "--batch", "64"))));
        if (cmd == "detect") {
            std::vector<std::string> images;
            for (int i = 3; i < argc; ++i) {
                if (std::strncmp(argv[i], "--", 2) == 0) { ++i; continue; }
                images.push_back(argv[i]);
            }
            if (images.empty()) return usage();
            return cmd_detect(model, images, std::atof(option(argc, argv, "--conf", "0")), std::atof(option(argc, argv, "--iou", "0")));
        }
        if (cmd == "classify") {
            std::vector<std::string> images;
            for (int i = 3; i < argc; ++i) {
                if (std::strncmp(argv[i], "--", 2) == 0) { ++i; continue; }
                images.push_back(argv[i]);
            }
            if (images.empty()) return usage();
            return cmd_classify(model, images, static_cast<size_t>(std::max(1LL, std::atoll(option(argc, argv, "--top", "5")))));
        }
        if (cmd == "ocr") {
            std::vector<std::string> images(argv + 3, argv + argc);
            if (images.empty()) return usage();
            return cmd_ocr(model, images);
        }
        if (cmd == "lines") {
            std::vector<std::string> images;
            for (int i = 3; i < argc; ++i) {
                if (std::strncmp(argv[i], "--", 2) == 0) { ++i; continue; }
                images.push_back(argv[i]);
            }
            if (images.empty()) return usage();
            return cmd_lines(model, images, option(argc, argv, "--ocr", ""));
        }
        if (cmd == "bench")
            return cmd_bench(model, std::max(1LL, std::atoll(option(argc, argv, "--batch", "1"))),
                             std::max(1, std::atoi(option(argc, argv, "--iters", "200"))),
                             std::atoi(option(argc, argv, "--threads", "0")),
                             std::max(1LL, std::atoll(option(argc, argv, "--len", "16"))),
                             std::max(1LL, std::atoll(option(argc, argv, "--size", "224"))));
        return usage();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "neuralnet: %s\n", e.what());
        return 1;
    }
}
