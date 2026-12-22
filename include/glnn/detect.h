// Images and object detection.
//
//   glnn::Detector det(glnn::Model::load("detector.gnn"));      // settings from the file's metadata
//   for (const glnn::Detection& d : det.detect(glnn::load_image("photo.jpg")))
//       printf("%s %.2f at %.0f,%.0f-%.0f,%.0f\n", det.labels[d.cls].c_str(), d.score, d.x1, d.y1, d.x2, d.y2);
//
// The model outputs [batch, boxes, 5 + classes] per candidate box: centre x, centre y, width,
// height (input pixels), objectness and class probabilities (YOLOX-style, already decoded in
// the model), optionally followed by keypoint x, y pairs (face landmarks). C++ then scores (objectness x best class), filters with per-class non-maximum
// suppression, and maps boxes back to the original image.
#pragma once

#include "glnn/model.h"

#include <cstdint>
#include <string>
#include <vector>

namespace glnn {

// 8-bit RGB image, rows top to bottom, pixels as R, G, B.
struct Image {
    int64_t width = 0, height = 0;
    std::vector<uint8_t> rgb;
};

// JPEG, PNG, BMP, GIF (first frame), PNM... Throws if the file can't be read.
Image load_image(const std::string& path);
Image load_image_from_memory(const uint8_t* data, size_t size);

// How a model wants its input image. Read from metadata {"preprocess": {...}}.
struct Preprocess {
    int64_t height = 0, width = 0;
    std::string resize = "letterbox";   // "letterbox" (keep aspect, pad bottom/right) or "stretch"
    std::string filter = "bilinear";    // "bilinear" or "area" (averages source pixels; better for big downscales)
    float pad_value = 114.0f;           // 0-255 scale
    float scale = 1.0f / 255.0f;        // pixel * scale, then (x - mean) / std per channel
    float mean[3] = {0, 0, 0}, std[3] = {1, 1, 1};
    bool bgr = false;                   // channel order of the model input
    static Preprocess from_json(const json::Value& v);
    json::Value to_json() const;
};

// Where the image landed inside the model input (letterbox keeps the top-left corner).
struct Placement {
    double scale = 1.0, scale_x = 1.0, scale_y = 1.0;
    int64_t resized_w = 0, resized_h = 0;
};

// Image -> [1, 3, height, width] model input. Resizing follows PyTorch's F.interpolate maths
// (bilinear with align_corners=False, or mode="area"), so Python and C++ give the same tensor.
Tensor preprocess(const Image& image, const Preprocess& p, Placement* placement = nullptr);

// Area resize of one plane, like F.interpolate(mode="area") (= adaptive average pooling).
void resize_area(const float* src, int64_t in_h, int64_t in_w, float* dst, int64_t out_h, int64_t out_w);

// Image classifiers: metadata {"classify": {"preprocess": {...}, "labels": [...]}}; the model
// outputs [1, classes] scores (probabilities if it ends in softmax/sigmoid).
struct Classification {
    int64_t cls = 0;
    float score = 0;
};
class ImageClassifier {
public:
    explicit ImageClassifier(Model model);
    std::vector<Classification> classify(const Image& image, size_t top_k = 5);
    Model model;
    Preprocess pre;
    std::vector<std::string> labels;
};

struct Detection {
    float x1 = 0, y1 = 0, x2 = 0, y2 = 0, score = 0;
    int64_t cls = 0;
    std::vector<float> keypoints;   // x, y pairs (e.g. face landmarks), when the model has them
};

// Per-class greedy NMS like torchvision.ops.nms: highest score first; drops boxes whose IoU with
// a kept box of the same class is > iou_threshold. Returns at most max_det, best first.
std::vector<Detection> nms(std::vector<Detection> dets, float iou_threshold, size_t max_det = 300);

// Decodes a [batch, boxes, 5 + classes + 2 * keypoints] output into detections per image (input
// pixel coords). Keypoints, if any, are x, y pairs after the class probabilities.
std::vector<std::vector<Detection>> decode_detections(const Tensor& output, float conf_threshold, float iou_threshold,
                                                      size_t max_det = 300, int64_t keypoints = 0);

class Detector {
public:
    // Reads metadata {"detection": {"preprocess": {...}, "labels": [...], "conf": 0.3, "iou": 0.5,
    //                              "keypoints": 0, "keypoint_names": [...]}}.
    explicit Detector(Model model);
    std::vector<Detection> detect(const Image& image);   // boxes in original image pixels

    Model model;
    Preprocess pre;
    std::vector<std::string> labels, keypoint_names;
    int64_t keypoints = 0;
    float conf = 0.3f, iou = 0.5f;
    size_t max_det = 300;
};

}  // namespace glnn
