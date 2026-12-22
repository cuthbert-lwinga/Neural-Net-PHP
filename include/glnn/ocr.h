// Reading a line of text from an image (OCR recognition), CRNN-style: a CNN turns the line into a
// sequence of columns, an LSTM/GRU reads it, and the output [batch, steps, 1 + characters] is
// decoded with CTC (best class per step, merge repeats, drop blanks).
//
//   glnn::TextLineReader ocr(glnn::Model::load("ocr_line.gnn"));
//   auto r = ocr.read(glnn::load_image("price_tag.png"));   // r.text, r.confidence
//
// Settings live in metadata {"ocr": {"height": 32, "charset": ["0", "1", ...], "blank": 0,
// "mean": 0.5, "std": 0.5, "min_width": 32, "max_width": 2048}}. Class 0 is the CTC blank and
// class i is charset[i - 1]. The image is made grey (0.299 R + 0.587 G + 0.114 B), resized to
// `height` keeping its shape (bilinear, PyTorch maths), then (pixel / 255 - mean) / std.
#pragma once

#include "glnn/detect.h"

#include <string>
#include <vector>

namespace glnn {

struct OcrSettings {
    int64_t height = 32, min_width = 32, max_width = 2048, blank = 0;
    float mean = 0.5f, std = 0.5f;
    std::vector<std::string> charset;
    static OcrSettings from_json(const json::Value& v);
};

struct OcrResult {
    std::string text;
    float confidence = 0;   // geometric mean of the best probability at each step
};

// Image -> [1, 1, height, width] model input.
Tensor ocr_preprocess(const Image& image, const OcrSettings& s);

// Greedy CTC decode of one sequence of scores [steps, classes] (logits or log-probabilities).
OcrResult ctc_greedy_decode(const float* scores, int64_t steps, int64_t classes, const OcrSettings& s);

class TextLineReader {
public:
    explicit TextLineReader(Model model);
    OcrResult read(const Image& line);
    Model model;
    OcrSettings settings;
};

}  // namespace glnn
