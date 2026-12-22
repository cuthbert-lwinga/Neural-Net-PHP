// Convolutional-network layers (Phase 2). Same data layout as PyTorch: images are
// [batch, channels, height, width] and 1-D signals are [batch, channels, length].
//
// These layers run trained models (e.g. exported from PyTorch); they can't be trained in C++
// yet, and Model::train() says so up front.
#pragma once

#include "neuralnet/layer.h"

namespace nn {

// Window settings for convolution and pooling. 1-D layers keep the height values at
// their defaults (kernel 1, stride 1, padding 0, dilation 1) and use the width ones.
struct Window {
    int64_t kh = 1, kw = 1;   // kernel size
    int64_t sh = 1, sw = 1;   // stride
    int64_t ph = 0, pw = 0;   // zero padding on each side
    int64_t dh = 1, dw = 1;   // dilation
};

// Settings shared by the layers below: read from / written to model files.
Window window_from_config(const json::Value& e, int dims, bool stride_defaults_to_kernel);
void window_to_config(const Window& w, int dims, json::Value& out, bool with_dilation);

// Convolution, PyTorch's Conv1d / Conv2d (zero padding).
// weight [out_channels, in_channels / groups, kh, kw] (1-D: [out, in / groups, k]), bias [out_channels].
// groups = in_channels gives a depthwise convolution (MobileNet-style), which has its own fast path.
class Conv : public Layer {
public:
    // Zero weights of the right shape (the loader fills them in).
    Conv(int dims, int64_t in_channels, int64_t out_channels, Window window, int64_t groups = 1);
    static std::unique_ptr<Conv> from_config(int dims, const json::Value& e);

    std::string type() const override { return dims == 1 ? "conv1d" : "conv2d"; }
    Shape output_shape(const Shape& input) const override;
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    std::vector<Param> params() override;
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Conv>(*this); }
    bool supports_training() const override { return false; }

    int64_t in_channels() const { return weight.dim(1) * groups; }
    int64_t out_channels() const { return weight.dim(0); }

    int dims;
    Window window;
    int64_t groups;
    Tensor weight, bias;

private:
    std::vector<float> col_;   // im2col buffer, reused between calls
};

// Max or average pooling, PyTorch's MaxPool1d/2d and AvgPool1d/2d.
// Max pooling ignores padding; average pooling follows count_include_pad and ceil_mode
// exactly as PyTorch does.
class Pool : public Layer {
public:
    enum class Mode { Max, Avg };
    Pool(int dims, Mode mode, Window window, bool ceil_mode = false, bool count_include_pad = true);
    static std::unique_ptr<Pool> from_config(int dims, Mode mode, const json::Value& e);

    std::string type() const override;
    Shape output_shape(const Shape& input) const override;
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Pool>(*this); }
    bool supports_training() const override { return false; }

    int dims;
    Mode mode;
    Window window;
    bool ceil_mode, count_include_pad;
};

// Adaptive pooling to a fixed output size, PyTorch's AdaptiveAvgPool1d/2d and
// AdaptiveMaxPool1d/2d. Output size 1 is global pooling.
class AdaptivePool : public Layer {
public:
    AdaptivePool(int dims, Pool::Mode mode, int64_t out_h, int64_t out_w);
    std::string type() const override;
    Shape output_shape(const Shape& input) const override;
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<AdaptivePool>(*this); }
    bool supports_training() const override { return false; }

    int dims;
    Pool::Mode mode;
    int64_t out_h, out_w;   // 1-D uses out_w
};

// Batch normalisation at inference time: y = x * scale[c] + shift[c] over channel dim 1.
// The exporter computes scale = gamma / sqrt(var + eps) and shift = beta - mean * scale, and
// folds it into the convolution before it when it can (then this layer isn't needed).
class BatchNorm : public Layer {
public:
    explicit BatchNorm(int64_t channels);
    std::string type() const override { return "batch_norm"; }
    Shape output_shape(const Shape& input) const override;
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    std::vector<Param> params() override;
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<BatchNorm>(*this); }
    bool supports_training() const override { return false; }

    Tensor scale, shift;
};

// Layer normalisation over the last dimension, PyTorch's LayerNorm(features).
class LayerNorm : public Layer {
public:
    LayerNorm(int64_t features, float eps = 1e-5f);
    std::string type() const override { return "layer_norm"; }
    Shape output_shape(const Shape& input) const override;
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    std::vector<Param> params() override;
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<LayerNorm>(*this); }
    bool supports_training() const override { return false; }

    float eps;
    Tensor weight, bias;
};

}  // namespace nn
