#include "neuralnet/detect.h"

#include "neuralnet/graph.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wpedantic"
#pragma GCC diagnostic ignored "-Wdouble-promotion"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#endif
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STBI_FAILURE_USERMSG
#include "stb_image.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace nn {

// ============================================================================ images

namespace {
Image from_stb(unsigned char* px, int w, int h, const std::string& what) {
    if (!px) throw std::runtime_error("image: can't read " + what + ": " + (stbi_failure_reason() ? stbi_failure_reason() : "unknown error"));
    Image img;
    img.width = w;
    img.height = h;
    img.rgb.assign(px, px + static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
    stbi_image_free(px);
    return img;
}
}  // namespace

Image load_image(const std::string& path) {
    int w = 0, h = 0, c = 0;
    unsigned char* px = stbi_load(path.c_str(), &w, &h, &c, 3);
    return from_stb(px, w, h, path);
}

Image load_image_from_memory(const uint8_t* data, size_t size) {
    int w = 0, h = 0, c = 0;
    unsigned char* px = stbi_load_from_memory(data, static_cast<int>(size), &w, &h, &c, 3);
    return from_stb(px, w, h, "image data");
}

Preprocess Preprocess::from_json(const json::Value& v) {
    Preprocess p;
    const json::Value& size = v.at("size");
    p.height = size[0].as_int();
    p.width = size[1].as_int();
    p.resize = v.get_string("resize", "letterbox");
    p.pad_value = static_cast<float>(v.get_number("pad_value", 114));
    p.scale = static_cast<float>(v.get_number("scale", 1.0 / 255.0));
    if (const json::Value* m = v.find("mean")) for (int i = 0; i < 3; ++i) p.mean[i] = static_cast<float>((*m)[static_cast<size_t>(i)].as_number());
    if (const json::Value* s = v.find("std")) for (int i = 0; i < 3; ++i) p.std[i] = static_cast<float>((*s)[static_cast<size_t>(i)].as_number());
    p.bgr = v.get_string("channels", "rgb") == "bgr";
    p.filter = v.get_string("filter", "bilinear");
    if (p.filter != "bilinear" && p.filter != "area") throw std::runtime_error("preprocess: filter must be bilinear or area");
    if (p.height < 1 || p.width < 1) throw std::runtime_error("preprocess: size must be positive");
    if (p.resize != "letterbox" && p.resize != "stretch") throw std::runtime_error("preprocess: resize must be letterbox or stretch");
    return p;
}

json::Value Preprocess::to_json() const {
    json::Value v = json::Value::object();
    json::Value s = json::Value::array();
    s.push_back(height);
    s.push_back(width);
    v["size"] = s;
    v["resize"] = resize;
    v["pad_value"] = static_cast<double>(pad_value);
    v["scale"] = static_cast<double>(scale);
    json::Value m = json::Value::array(), d = json::Value::array();
    for (int i = 0; i < 3; ++i) { m.push_back(static_cast<double>(mean[i])); d.push_back(static_cast<double>(std[i])); }
    v["mean"] = m;
    v["std"] = d;
    v["channels"] = bgr ? "bgr" : "rgb";
    v["filter"] = filter;
    return v;
}

Tensor preprocess(const Image& img, const Preprocess& p, Placement* where) {
    if (img.width < 1 || img.height < 1 || img.rgb.size() != static_cast<size_t>(img.width * img.height * 3))
        throw std::invalid_argument("preprocess: empty or malformed image");
    const int64_t H = p.height, W = p.width, h = img.height, w = img.width;
    Placement pl;
    int64_t nh = H, nw = W;
    if (p.resize == "letterbox") {
        pl.scale = std::min(static_cast<double>(H) / static_cast<double>(h), static_cast<double>(W) / static_cast<double>(w));
        nh = std::max<int64_t>(1, static_cast<int64_t>(static_cast<double>(h) * pl.scale));
        nw = std::max<int64_t>(1, static_cast<int64_t>(static_cast<double>(w) * pl.scale));
        pl.scale_x = pl.scale_y = pl.scale;
    } else {
        pl.scale_x = static_cast<double>(W) / static_cast<double>(w);
        pl.scale_y = static_cast<double>(H) / static_cast<double>(h);
        pl.scale = std::min(pl.scale_x, pl.scale_y);
    }
    pl.resized_w = nw;
    pl.resized_h = nh;
    if (where) *where = pl;

    Tensor out({1, 3, H, W}, p.pad_value);
    std::vector<float> plane(static_cast<size_t>(h * w)), resized(static_cast<size_t>(nh * nw));
    for (int c = 0; c < 3; ++c) {
        for (int64_t i = 0; i < h * w; ++i) plane[static_cast<size_t>(i)] = img.rgb[static_cast<size_t>(i * 3 + c)];
        if (p.filter == "area") resize_area(plane.data(), h, w, resized.data(), nh, nw);
        else resize_bilinear(plane.data(), h, w, resized.data(), nh, nw, false);
        const int oc = p.bgr ? 2 - c : c;
        float* dst = out.data() + oc * H * W;
        for (int64_t y = 0; y < nh; ++y) std::copy(resized.data() + y * nw, resized.data() + (y + 1) * nw, dst + y * W);
    }
    for (int c = 0; c < 3; ++c) {
        float* dst = out.data() + c * H * W;
        for (int64_t i = 0; i < H * W; ++i) dst[i] = (dst[i] * p.scale - p.mean[c]) / p.std[c];
    }
    return out;
}

void resize_area(const float* src, int64_t ih, int64_t iw, float* dst, int64_t oh, int64_t ow) {
    for (int64_t y = 0; y < oh; ++y) {
        const int64_t y0 = (y * ih) / oh, y1 = ((y + 1) * ih + oh - 1) / oh;
        for (int64_t x = 0; x < ow; ++x) {
            const int64_t x0 = (x * iw) / ow, x1 = ((x + 1) * iw + ow - 1) / ow;
            double sum = 0.0;
            for (int64_t yy = y0; yy < y1; ++yy)
                for (int64_t xx = x0; xx < x1; ++xx) sum += src[yy * iw + xx];
            dst[y * ow + x] = static_cast<float>(sum / static_cast<double>((y1 - y0) * (x1 - x0)));
        }
    }
}

ImageClassifier::ImageClassifier(Model m) : model(std::move(m)) {
    const json::Value* c = model.metadata.find("classify");
    if (!c) throw std::runtime_error("classifier: model metadata has no \"classify\" section");
    pre = Preprocess::from_json(c->at("preprocess"));
    if (const json::Value* l = c->find("labels")) for (const json::Value& s : l->items()) labels.push_back(s.as_string());
}

std::vector<Classification> ImageClassifier::classify(const Image& image, size_t top_k) {
    Tensor y = model.predict(preprocess(image, pre));
    std::vector<Classification> all;
    for (int64_t i = 0; i < y.size(); ++i) all.push_back({i, y[i]});
    std::stable_sort(all.begin(), all.end(), [](const Classification& a, const Classification& b) { return a.score > b.score; });
    if (all.size() > top_k) all.resize(top_k);
    return all;
}

// ============================================================================ detection

namespace {
float iou(const Detection& a, const Detection& b) {
    const float area_a = (a.x2 - a.x1) * (a.y2 - a.y1), area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    const float w = std::max(0.0f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
    const float h = std::max(0.0f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
    const float inter = w * h;
    return inter / (area_a + area_b - inter);
}
}  // namespace

std::vector<Detection> nms(std::vector<Detection> dets, float iou_threshold, size_t max_det) {
    std::stable_sort(dets.begin(), dets.end(), [](const Detection& a, const Detection& b) { return a.score > b.score; });
    std::vector<Detection> kept;
    std::vector<char> removed(dets.size(), 0);
    for (size_t i = 0; i < dets.size() && kept.size() < max_det; ++i) {
        if (removed[i]) continue;
        kept.push_back(dets[i]);
        for (size_t j = i + 1; j < dets.size(); ++j)
            if (!removed[j] && dets[j].cls == dets[i].cls && iou(dets[i], dets[j]) > iou_threshold) removed[j] = 1;
    }
    return kept;
}

std::vector<std::vector<Detection>> decode_detections(const Tensor& out, float conf, float iou_threshold, size_t max_det,
                                                      int64_t keypoints) {
    if (keypoints < 0) throw std::invalid_argument("detect: negative keypoint count");
    if (out.ndim() != 3 || out.dim(2) < 6 + 2 * keypoints)
        throw std::invalid_argument("detect: model output must be [batch, boxes, 5 + classes + 2 * keypoints], got " + shape_str(out.shape()));
    const int64_t N = out.dim(0), A = out.dim(1), K = out.dim(2), C = K - 5 - 2 * keypoints;
    std::vector<std::vector<Detection>> result(static_cast<size_t>(N));
    for (int64_t n = 0; n < N; ++n) {
        std::vector<Detection> cands;
        for (int64_t a = 0; a < A; ++a) {
            const float* r = out.data() + (n * A + a) * K;
            int64_t best = 0;
            for (int64_t c = 1; c < C; ++c) if (r[5 + c] > r[5 + best]) best = c;
            const float score = r[4] * r[5 + best];
            if (score < conf) continue;
            Detection d;
            d.x1 = r[0] - r[2] / 2;
            d.y1 = r[1] - r[3] / 2;
            d.x2 = r[0] + r[2] / 2;
            d.y2 = r[1] + r[3] / 2;
            d.score = score;
            d.cls = best;
            d.keypoints.assign(r + 5 + C, r + 5 + C + 2 * keypoints);
            cands.push_back(d);
        }
        result[static_cast<size_t>(n)] = nms(std::move(cands), iou_threshold, max_det);
    }
    return result;
}

Detector::Detector(Model m) : model(std::move(m)) {
    const json::Value* d = model.metadata.find("detection");
    if (!d) throw std::runtime_error("detector: model metadata has no \"detection\" section");
    pre = Preprocess::from_json(d->at("preprocess"));
    if (const json::Value* l = d->find("labels")) for (const json::Value& s : l->items()) labels.push_back(s.as_string());
    conf = static_cast<float>(d->get_number("conf", 0.3));
    iou = static_cast<float>(d->get_number("iou", 0.5));
    max_det = static_cast<size_t>(d->get_number("max_det", 300));
    keypoints = static_cast<int64_t>(d->get_number("keypoints", 0));
    if (const json::Value* k = d->find("keypoint_names")) for (const json::Value& s : k->items()) keypoint_names.push_back(s.as_string());
}

std::vector<Detection> Detector::detect(const Image& image) {
    Placement pl;
    Tensor x = preprocess(image, pre, &pl);
    std::vector<Detection> dets = decode_detections(model.predict(x), conf, iou, max_det, keypoints)[0];
    for (Detection& d : dets) {
        for (size_t k = 0; k + 1 < d.keypoints.size(); k += 2) {
            d.keypoints[k] = static_cast<float>(d.keypoints[k] / pl.scale_x);
            d.keypoints[k + 1] = static_cast<float>(d.keypoints[k + 1] / pl.scale_y);
        }
        d.x1 = std::clamp(static_cast<float>(d.x1 / pl.scale_x), 0.0f, static_cast<float>(image.width));
        d.x2 = std::clamp(static_cast<float>(d.x2 / pl.scale_x), 0.0f, static_cast<float>(image.width));
        d.y1 = std::clamp(static_cast<float>(d.y1 / pl.scale_y), 0.0f, static_cast<float>(image.height));
        d.y2 = std::clamp(static_cast<float>(d.y2 / pl.scale_y), 0.0f, static_cast<float>(image.height));
    }
    return dets;
}


Image crop_image(const Image& img, double x1, double y1, double x2, double y2) {
    if (img.width <= 0 || img.height <= 0) throw std::invalid_argument("crop_image: empty image");
    const int64_t a = std::clamp<int64_t>(static_cast<int64_t>(std::floor(x1)), 0, img.width - 1);
    const int64_t b = std::clamp<int64_t>(static_cast<int64_t>(std::floor(y1)), 0, img.height - 1);
    const int64_t c = std::clamp<int64_t>(static_cast<int64_t>(std::ceil(x2)), a + 1, img.width);
    const int64_t d = std::clamp<int64_t>(static_cast<int64_t>(std::ceil(y2)), b + 1, img.height);
    Image out;
    out.width = c - a;
    out.height = d - b;
    out.rgb.resize(static_cast<size_t>(out.width * out.height * 3));
    for (int64_t y = b; y < d; ++y)
        std::copy(img.rgb.begin() + (y * img.width + a) * 3, img.rgb.begin() + (y * img.width + c) * 3,
                  out.rgb.begin() + (y - b) * out.width * 3);
    return out;
}

TextLineSettings TextLineSettings::from_json(const json::Value& v) {
    TextLineSettings s;
    s.pre = Preprocess::from_json(v.at("preprocess"));
    s.stride = v.get_number("stride", 4);
    s.threshold = v.get_number("threshold", 0.3);
    s.box_threshold = v.get_number("box_threshold", 0.5);
    s.shrink = v.get_number("shrink", 0.2);
    s.min_pixels = static_cast<int64_t>(v.get_number("min_pixels", 3));
    return s;
}

std::vector<TextLine> decode_text_lines(const float* p, int64_t h, int64_t w, const TextLineSettings& s,
                                        double sx, double sy, int64_t image_w, int64_t image_h) {
    // Same walk as python/export_pytorch.py decode_text_lines (stack flood fill, 4 neighbours).
    const size_t n_cells = static_cast<size_t>(h * w);
    std::vector<uint8_t> on(n_cells), seen(n_cells, 0);
    for (size_t i = 0; i < n_cells; ++i) on[i] = static_cast<double>(p[i]) > s.threshold;
    std::vector<TextLine> boxes;
    std::vector<std::pair<int64_t, int64_t>> stack;
    const double W = static_cast<double>(image_w), H = static_cast<double>(image_h);
    auto clampd = [](double v, double hi) { return std::min(std::max(v, 0.0), hi); };
    for (int64_t y0 = 0; y0 < h; ++y0) {
        for (int64_t x0 = 0; x0 < w; ++x0) {
            const size_t i0 = static_cast<size_t>(y0 * w + x0);
            if (!on[i0] || seen[i0]) continue;
            seen[i0] = 1;
            stack.assign(1, {y0, x0});
            int64_t n = 0, x1 = x0, y1 = y0, x2 = x0, y2 = y0;
            double total = 0;
            while (!stack.empty()) {
                auto [y, x] = stack.back();
                stack.pop_back();
                ++n;
                total += static_cast<double>(p[y * w + x]);
                x1 = std::min(x1, x); y1 = std::min(y1, y); x2 = std::max(x2, x); y2 = std::max(y2, y);
                const int64_t ny[4] = {y - 1, y + 1, y, y}, nx[4] = {x, x, x - 1, x + 1};
                for (int k = 0; k < 4; ++k) {
                    if (ny[k] < 0 || ny[k] >= h || nx[k] < 0 || nx[k] >= w) continue;
                    const size_t j = static_cast<size_t>(ny[k] * w + nx[k]);
                    if (on[j] && !seen[j]) { seen[j] = 1; stack.push_back({ny[k], nx[k]}); }
                }
            }
            const double score = total / static_cast<double>(n);
            if (n < s.min_pixels || score < s.box_threshold) continue;
            double bx1 = static_cast<double>(x1) * s.stride, by1 = static_cast<double>(y1) * s.stride;
            double bx2 = static_cast<double>(x2 + 1) * s.stride, by2 = static_cast<double>(y2 + 1) * s.stride;
            const double grow = s.shrink * (by2 - by1) / (1.0 - 2.0 * s.shrink);
            bx1 -= grow; by1 -= grow; bx2 += grow; by2 += grow;
            const double b[4] = {clampd(bx1 / sx, W), clampd(by1 / sy, H), clampd(bx2 / sx, W), clampd(by2 / sy, H)};
            if (b[2] - b[0] >= 1 && b[3] - b[1] >= 1)
                boxes.push_back({static_cast<float>(b[0]), static_cast<float>(b[1]), static_cast<float>(b[2]),
                                 static_cast<float>(b[3]), static_cast<float>(score)});
        }
    }
    std::stable_sort(boxes.begin(), boxes.end(), [](const TextLine& a, const TextLine& b) {
        if (a.y1 != b.y1) return a.y1 < b.y1;
        if (a.x1 != b.x1) return a.x1 < b.x1;
        if (a.x2 != b.x2) return a.x2 < b.x2;
        return a.y2 < b.y2;
    });
    return boxes;
}

TextLineDetector::TextLineDetector(Model m) : model(std::move(m)) {
    const json::Value* t = model.metadata.find("textlines");
    if (!t) throw std::runtime_error("text-line detector: model metadata has no \"textlines\" section");
    settings = TextLineSettings::from_json(*t);
}

std::vector<TextLine> TextLineDetector::detect(const Image& image) {
    Placement pl;
    Tensor x = preprocess(image, settings.pre, &pl);
    Tensor y = model.predict(x);
    const auto& sh = y.shape();
    if (sh.size() != 4 || sh[0] != 1 || sh[1] != 1)
        throw std::runtime_error("text-line detector: expected a [1, 1, h, w] output, got " + shape_str(sh));
    return decode_text_lines(y.data(), sh[2], sh[3], settings, pl.scale_x, pl.scale_y, image.width, image.height);
}

}  // namespace nn
