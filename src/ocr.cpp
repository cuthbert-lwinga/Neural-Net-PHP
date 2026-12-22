#include "neuralnet/ocr.h"

#include "neuralnet/graph.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace nn {

OcrSettings OcrSettings::from_json(const json::Value& v) {
    OcrSettings s;
    s.height = static_cast<int64_t>(v.get_number("height", 32));
    s.min_width = static_cast<int64_t>(v.get_number("min_width", 32));
    s.max_width = static_cast<int64_t>(v.get_number("max_width", 2048));
    s.blank = static_cast<int64_t>(v.get_number("blank", 0));
    s.mean = static_cast<float>(v.get_number("mean", 0.5));
    s.std = static_cast<float>(v.get_number("std", 0.5));
    for (const json::Value& c : v.at("charset").items()) s.charset.push_back(c.as_string());
    if (s.height < 1 || s.min_width < 1 || s.max_width < s.min_width) throw std::runtime_error("ocr: bad size settings");
    if (s.charset.empty()) throw std::runtime_error("ocr: empty charset");
    if (s.blank != 0) throw std::runtime_error("ocr: only blank = 0 is supported");
    return s;
}

Tensor ocr_preprocess(const Image& img, const OcrSettings& s) {
    if (img.width < 1 || img.height < 1 || img.rgb.size() != static_cast<size_t>(img.width * img.height * 3))
        throw std::invalid_argument("ocr: empty or malformed image");
    const int64_t h = img.height, w = img.width, H = s.height;
    const int64_t W = std::clamp<int64_t>(static_cast<int64_t>(std::lround(static_cast<double>(w) * H / h)), s.min_width, s.max_width);
    std::vector<float> grey(static_cast<size_t>(h * w));
    for (int64_t i = 0; i < h * w; ++i) {
        const uint8_t* p = img.rgb.data() + i * 3;
        grey[static_cast<size_t>(i)] = 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
    }
    Tensor out({1, 1, H, W});
    resize_bilinear(grey.data(), h, w, out.data(), H, W, false);
    for (int64_t i = 0; i < out.size(); ++i) out[i] = (out[i] / 255.0f - s.mean) / s.std;
    return out;
}

OcrResult ctc_greedy_decode(const float* scores, int64_t steps, int64_t classes, const OcrSettings& s) {
    if (classes != static_cast<int64_t>(s.charset.size()) + 1)
        throw std::invalid_argument("ocr: model has " + std::to_string(classes) + " classes but the charset has " +
                                    std::to_string(s.charset.size()) + " characters (+1 blank)");
    OcrResult r;
    double log_conf = 0.0;
    int64_t prev = -1;
    for (int64_t t = 0; t < steps; ++t) {
        const float* row = scores + t * classes;
        int64_t best = 0;
        float mx = row[0];
        for (int64_t c = 1; c < classes; ++c) if (row[c] > mx) { mx = row[c]; best = c; }
        double sum = 0.0;   // softmax probability of the best class (works for logits and log-probs)
        for (int64_t c = 0; c < classes; ++c) sum += std::exp(static_cast<double>(row[c] - mx));
        log_conf += -std::log(sum);
        if (best != s.blank && best != prev) r.text += s.charset[static_cast<size_t>(best - 1)];
        prev = best;
    }
    r.confidence = steps > 0 ? static_cast<float>(std::exp(log_conf / static_cast<double>(steps))) : 0.0f;
    return r;
}

TextLineReader::TextLineReader(Model m) : model(std::move(m)) {
    const json::Value* o = model.metadata.find("ocr");
    if (!o) throw std::runtime_error("ocr: model metadata has no \"ocr\" section");
    settings = OcrSettings::from_json(*o);
}

OcrResult TextLineReader::read(const Image& line) {
    Tensor y = model.predict(ocr_preprocess(line, settings));
    if (y.ndim() != 3 || y.dim(0) != 1) throw std::runtime_error("ocr: model output must be [1, steps, classes], got " + shape_str(y.shape()));
    return ctc_greedy_decode(y.data(), y.dim(1), y.dim(2), settings);
}

}  // namespace nn
