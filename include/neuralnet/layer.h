// Base class for every layer. A model is a chain: input -> layer -> layer -> ... -> output.
//
// The model owns the activation buffers between layers and keeps them alive from
// forward() until backward(), so layers may keep a pointer to their input instead of copying it.
#pragma once

#include "neuralnet/json.h"
#include "neuralnet/tensor.h"

#include <memory>
#include <string>
#include <vector>

namespace nn {

// A trainable tensor and its gradient. Optimizers update value using grad.
struct Param {
    std::string name;   // "weight", "bias"
    Tensor* value;
    Tensor* grad;
};

class Layer {
public:
    virtual ~Layer() = default;

    // Type id written to model files: "dense", "relu", ...
    virtual std::string type() const = 0;

    // Output shape for an input shape (dim 0 is the batch and may be -1). Throws if the
    // input doesn't fit this layer.
    virtual Shape output_shape(const Shape& input) const { return input; }

    // y = f(x). training=true keeps what backward() needs and turns on training-only
    // behaviour (dropout).
    virtual void forward(const Tensor& x, Tensor& y, bool training) = 0;

    // Given dL/dy, writes dL/dx and fills parameter gradients. Only valid right after a
    // forward(training=true) on the same batch.
    virtual void backward(const Tensor& dy, Tensor& dx) = 0;

    virtual std::vector<Param> params() { return {}; }

    // Graph models: layers that combine several inputs (add, concat, ...) override these.
    // The defaults pass a single input to output_shape() / forward().
    virtual Shape output_shape_multi(const std::vector<Shape>& inputs) const;
    virtual void forward_multi(const std::vector<const Tensor*>& inputs, Tensor& y, bool training);

    // Penalty added to the loss (L1/L2); its gradient is added in backward().
    virtual double regularization_loss() const { return 0.0; }

    // Settings saved in the model file (not the weights).
    virtual json::Value config() const { return json::Value::object(); }

    virtual std::unique_ptr<Layer> clone() const = 0;

    // False for layers that only run trained models (convolution, pooling, recurrent...):
    // Model::train() refuses them up front instead of failing mid-way.
    virtual bool supports_training() const { return true; }

    std::string name;   // optional; used for weight names in saved files
};

}  // namespace nn
