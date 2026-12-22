// Built-in layers.
#pragma once

#include "neuralnet/layer.h"

#include <random>

namespace nn {

// L1/L2 penalties for a Dense layer's weights and biases.
struct DenseRegularization {
    double weight_l1 = 0.0, weight_l2 = 0.0, bias_l1 = 0.0, bias_l2 = 0.0;
};

// Fully connected: y = x . W + b.  W is [in, out], b is [out].
// Works on the last dimension, like PyTorch's Linear: [batch, ..., in] -> [batch, ..., out]
// (use Flatten first to feed it an image).
class Dense : public Layer {
public:
    using Regularization = DenseRegularization;

    // Glorot-uniform weights, zero biases.
    Dense(int64_t in_features, int64_t out_features, Regularization reg = {});
    // Takes given weights (used when loading a file).
    Dense(Tensor weight, Tensor bias, Regularization reg = {});

    std::string type() const override { return "dense"; }
    Shape output_shape(const Shape& input) const override;
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    std::vector<Param> params() override;
    double regularization_loss() const override;
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Dense>(*this); }

    int64_t in_features() const { return weight.dim(0); }
    int64_t out_features() const { return weight.dim(1); }

    Tensor weight, bias, d_weight, d_bias;
    Regularization reg;

private:
    const Tensor* x_ = nullptr;
};

// Element-wise activations ------------------------------------------------------------

class ReLU : public Layer {
public:
    std::string type() const override { return "relu"; }
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<ReLU>(*this); }
private:
    const Tensor* x_ = nullptr;
};

class LeakyReLU : public Layer {
public:
    explicit LeakyReLU(float negative_slope = 0.01f) : slope(negative_slope) {}
    std::string type() const override { return "leaky_relu"; }
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<LeakyReLU>(*this); }
    float slope;
private:
    const Tensor* x_ = nullptr;
};

class Sigmoid : public Layer {
public:
    std::string type() const override { return "sigmoid"; }
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Sigmoid>(*this); }
private:
    Tensor y_;
};

class Tanh : public Layer {
public:
    std::string type() const override { return "tanh"; }
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Tanh>(*this); }
private:
    Tensor y_;
};

// Passes values through unchanged (linear output for regression).
class Linear : public Layer {
public:
    std::string type() const override { return "linear"; }
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Linear>(*this); }
};

// Softmax over the last dimension.
class Softmax : public Layer {
public:
    std::string type() const override { return "softmax"; }
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Softmax>(*this); }
    const Tensor& last_output() const { return y_; }
private:
    Tensor y_;
};

// More element-wise activations, used by modern CNNs (PyTorch's formulas).
//   relu6: min(max(x, 0), 6)          silu: x * sigmoid(x)
//   gelu: x * Phi(x) (erf)            gelu_tanh: the tanh approximation
//   hardsigmoid: relu6(x + 3) / 6     hardswish: x * hardsigmoid(x)
//   exp: e^x (detection heads decode box sizes with it)
class Activation : public Layer {
public:
    enum class Kind { ReLU6, SiLU, GELU, GELUTanh, Hardsigmoid, Hardswish, Exp };
    explicit Activation(Kind k) : kind(k) {}
    static Kind parse(const std::string& type);   // throws for unknown names
    static bool known(const std::string& type);
    std::string type() const override;
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Activation>(*this); }
    Kind kind;
private:
    const Tensor* x_ = nullptr;
};

// Other ------------------------------------------------------------------------------

// Training: zeroes a `rate` share of values at random and scales the rest by 1/(1-rate).
// Inference: passes values through unchanged.
class Dropout : public Layer {
public:
    explicit Dropout(float drop_rate);
    std::string type() const override { return "dropout"; }
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Dropout>(*this); }
    float rate;
private:
    Tensor mask_;
    bool trained_ = false;
};

// Merges dimensions start_dim..end_dim into one, like torch.flatten. The default (1, -1) gives
// [batch, a, b, ...] -> [batch, a*b*...].
class Flatten : public Layer {
public:
    explicit Flatten(int start = 1, int end = -1) : start_dim(start), end_dim(end) {}
    std::string type() const override { return "flatten"; }
    Shape output_shape(const Shape& input) const override;
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Flatten>(*this); }
    int start_dim, end_dim;
private:
    Shape in_shape_;
};

}  // namespace nn
