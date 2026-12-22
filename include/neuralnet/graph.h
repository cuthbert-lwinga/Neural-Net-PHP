// Layers for graph models (ResNet, MobileNetV2/V3, EfficientNet, detectors): layers that combine
// several inputs, and the shape operations PyTorch models use between layers.
//
// In a Model, a layer normally reads the layer before it. Model::connect() lets a layer read
// any earlier layers instead (or the model input), which is how shortcuts are built:
//
//   int in = m.size() - 1;                      // block input
//   m.add<Conv>(...); m.add<ReLU>(); m.add<Conv>(...);
//   m.connect(std::make_unique<Binary>(Binary::Op::Add), {in, (int)m.size() - 1});   // x + f(x)
//
// These layers run trained models; Model::train() refuses graphs and these layers.
#pragma once

#include "neuralnet/layer.h"

namespace nn {

// Shape two inputs broadcast to, NumPy/PyTorch rules (sizes are matched from the right; a size
// of 1 stretches). -1 (unknown) is allowed.
Shape broadcast_shapes(const Shape& a, const Shape& b);

// Element-wise a (op) b with broadcasting: "add", "sub", "mul", "div". Add also takes more than
// two inputs (summed left to right).
class Binary : public Layer {
public:
    enum class Op { Add, Sub, Mul, Div };
    explicit Binary(Op o) : op(o) {}
    static Op parse(const std::string& type);
    static bool known(const std::string& type);
    std::string type() const override;
    Shape output_shape_multi(const std::vector<Shape>& inputs) const override;
    void forward_multi(const std::vector<const Tensor*>& inputs, Tensor& y, bool training) override;
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Binary>(*this); }
    bool supports_training() const override { return false; }
    Op op;
};

// y = x * scale + shift with scalar scale/shift (x + 3, x * 0.5, 1 - x, ...).
class Affine : public Layer {
public:
    Affine(float scale_, float shift_) : scale(scale_), shift(shift_) {}
    std::string type() const override { return "affine"; }
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Affine>(*this); }
    float scale, shift;
};

// Joins inputs along one dimension (torch.cat). The batch dimension can't be joined.
class Concat : public Layer {
public:
    explicit Concat(int axis_) : axis(axis_) {}
    std::string type() const override { return "concat"; }
    Shape output_shape_multi(const std::vector<Shape>& inputs) const override;
    void forward_multi(const std::vector<const Tensor*>& inputs, Tensor& y, bool training) override;
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Concat>(*this); }
    bool supports_training() const override { return false; }
    int axis;
};

// x[..., start:end:step, ...] along one dimension, Python rules for negative and out-of-range
// values. end = kEnd means "to the end".
class Slice : public Layer {
public:
    static constexpr int64_t kEnd = INT64_MAX;
    Slice(int axis_, int64_t start_, int64_t end_ = kEnd, int64_t step_ = 1);
    std::string type() const override { return "slice"; }
    Shape output_shape(const Shape& input) const override;
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Slice>(*this); }
    bool supports_training() const override { return false; }
    int axis;
    int64_t start, end, step;
};

// A fixed tensor (detection grids, scales...). Ignores its input; broadcasts against the batch.
class Constant : public Layer {
public:
    explicit Constant(Tensor v) : value(std::move(v)) {}
    std::string type() const override { return "constant"; }
    Shape output_shape_multi(const std::vector<Shape>&) const override { return value.shape(); }
    Shape output_shape(const Shape&) const override { return value.shape(); }
    void forward_multi(const std::vector<const Tensor*>&, Tensor& y, bool) override { y = value; }
    void forward(const Tensor&, Tensor& y, bool) override { y = value; }
    void backward(const Tensor& dy, Tensor& dx) override;
    std::vector<Param> params() override { return {{"value", &value, nullptr}}; }
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Constant>(*this); }
    bool supports_training() const override { return false; }
    Tensor value;
};

// Keeps the batch size and reshapes the rest to `shape` (one entry may be -1).
class Reshape : public Layer {
public:
    explicit Reshape(Shape s) : shape(std::move(s)) {}
    std::string type() const override { return "reshape"; }
    Shape output_shape(const Shape& input) const override;
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Reshape>(*this); }
    bool supports_training() const override { return false; }
    Shape shape;
};

// Reorders dimensions (x.permute(dims)); dims[0] must stay 0, the batch.
class Permute : public Layer {
public:
    explicit Permute(std::vector<int> d);
    std::string type() const override { return "permute"; }
    Shape output_shape(const Shape& input) const override;
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Permute>(*this); }
    bool supports_training() const override { return false; }
    std::vector<int> dims;
};

// Resizes [batch, channels, height, width] like F.interpolate / nn.Upsample: mode "nearest" or
// "bilinear" (align_corners false or true), by scale factors or to a fixed size.
class Upsample : public Layer {
public:
    Upsample(std::string mode, double scale_h, double scale_w, int64_t size_h = 0, int64_t size_w = 0, bool align_corners = false);
    std::string type() const override { return "upsample"; }
    Shape output_shape(const Shape& input) const override;
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Upsample>(*this); }
    bool supports_training() const override { return false; }
    std::string mode;
    double scale_h, scale_w;     // used when size_h/size_w are 0
    int64_t size_h, size_w;
    bool align_corners;
};

// Mean over the given (non-batch) dimensions, optionally keeping them as size 1.
class ReduceMean : public Layer {
public:
    ReduceMean(std::vector<int> d, bool keep) : dims(std::move(d)), keepdim(keep) {}
    std::string type() const override { return "mean"; }
    Shape output_shape(const Shape& input) const override;
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<ReduceMean>(*this); }
    bool supports_training() const override { return false; }
    std::vector<int> dims;
    bool keepdim;
};

// Constant padding of the non-batch dimensions (F.pad with mode="constant"). pads[i] = {before, after}
// for dimension i + 1.
class Pad : public Layer {
public:
    Pad(std::vector<std::pair<int64_t, int64_t>> p, float v);
    std::string type() const override { return "pad"; }
    Shape output_shape(const Shape& input) const override;
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Pad>(*this); }
    bool supports_training() const override { return false; }
    std::vector<std::pair<int64_t, int64_t>> pads;
    float value;
};

// Resizes one image plane like F.interpolate(mode="bilinear", antialias=False). Shared with the
// image pre-processing so both give identical numbers.
void resize_bilinear(const float* src, int64_t in_h, int64_t in_w, float* dst, int64_t out_h, int64_t out_w,
                     bool align_corners, double scale_h = 0, double scale_w = 0);

}  // namespace nn
