// A model is an ordered list of layers, plus (for training) a loss, optimizer and accuracy.
// Each layer reads the layer before it (a chain), unless connect() gave it other inputs: then it
// is a graph (shortcuts, branches), which runs trained models but can't be trained in C++.
//
//   nn::Model m;
//   m.add<nn::Dense>(2, 64);  m.add<nn::ReLU>();
//   m.add<nn::Dense>(64, 3);  m.add<nn::Softmax>();
//   m.set(std::make_unique<nn::CategoricalCrossentropy>(), std::make_unique<nn::Adam>(0.005),
//         std::make_unique<nn::CategoricalAccuracy>());
//   m.train(X, y, {.epochs = 20, .batch_size = 64});
//   m.save("spiral.nnp");
//   auto loaded = nn::Model::load("spiral.nnp");
//   nn::Tensor probs = loaded.predict(X_new);
//
// A Model keeps working buffers, so one Model must not run forward/predict on two threads at
// once. For parallel serving, give each thread its own copy (Model is copyable).
#pragma once

#include "neuralnet/accuracy.h"
#include "neuralnet/json.h"
#include "neuralnet/layer.h"
#include "neuralnet/loss.h"
#include "neuralnet/optimizer.h"

#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace nn {

struct TrainOptions {
    int epochs = 1;
    int64_t batch_size = 32;         // 0 = whole dataset per step
    bool shuffle = true;             // new order every epoch
    int64_t print_every = 0;         // print every N steps; 0 = one line per epoch
    bool verbose = true;
    const Tensor* val_x = nullptr;   // optional validation set, checked after each epoch
    const Tensor* val_y = nullptr;
};

struct Metrics {
    double loss = NAN;
    double data_loss = NAN;
    double regularization_loss = NAN;
    double accuracy = NAN;           // NaN if no accuracy metric is set
};

struct EpochStats {
    int epoch = 0;
    Metrics train;
    Metrics validation;              // NaN fields if there was no validation set
    double seconds = 0.0;
};

class Model {
public:
    Model() = default;
    Model(const Model& other);                 // copies layers, loss and accuracy; not optimizer state
    Model& operator=(const Model& other);
    Model(Model&&) noexcept = default;
    Model& operator=(Model&&) noexcept = default;

    Layer& add(std::unique_ptr<Layer> layer);
    template <class L, class... Args>
    L& add(Args&&... args) {
        auto p = std::make_unique<L>(std::forward<Args>(args)...);
        L& ref = *p;
        add(std::move(p));
        return ref;
    }

    // Adds a layer that reads the outputs of earlier layers (by index; -1 = the model input),
    // e.g. connect(make_unique<Binary>(Binary::Op::Add), {3, 7}) for a shortcut. Returns its index.
    int connect(std::unique_ptr<Layer> layer, std::vector<int> inputs);
    // Inputs of layer i as connect() gave them; empty = the layer before it.
    const std::vector<int>& inputs_of(size_t i) const { return inputs_.at(i); }
    // True when every layer reads the one before it (the only kind train() accepts).
    bool is_chain() const;

    void set(std::unique_ptr<Loss> loss, std::unique_ptr<Optimizer> optimizer, std::unique_ptr<Accuracy> accuracy = nullptr);
    Loss* loss() const { return loss_.get(); }
    Optimizer* optimizer() const { return optimizer_.get(); }
    Accuracy* accuracy() const { return accuracy_.get(); }

    // Declares the input shape (dim 0 = batch, use -1) and checks every layer accepts it.
    // Optional, but saved files then record it and loading validates the chain.
    void set_input_shape(const Shape& shape);
    const Shape& input_shape() const { return input_shape_; }

    std::vector<EpochStats> train(const Tensor& X, const Tensor& y, const TrainOptions& options = {});
    // One pass over the rows of X in the given order (empty = 0..n-1), batch rows per optimizer
    // step (0 = all at once). What train() runs each epoch; lets callers (PHP) own the loop.
    Metrics train_epoch(const Tensor& X, const Tensor& y, const std::vector<int64_t>& order, int64_t batch_size,
                        int64_t print_every = 0);
    Metrics evaluate(const Tensor& X, const Tensor& y, int64_t batch_size = 0);
    Tensor predict(const Tensor& X, int64_t batch_size = 0);

    // Runs the chain once. The returned reference points at an internal buffer that the next
    // call overwrites. With training=true, x must stay alive until backward().
    const Tensor& forward(const Tensor& x, bool training);
    // Back-propagates the loss for the last training forward() and returns the data loss.
    double backward(const Tensor& target);

    void save(const std::string& path) const;
    static Model load(const std::string& path);

    std::string summary() const;
    size_t size() const { return layers_.size(); }
    Layer& layer(size_t i) { return *layers_.at(i); }
    const Layer& layer(size_t i) const { return *layers_.at(i); }
    int64_t parameter_count() const;
    double regularization_loss() const;

    json::Value metadata = json::Value::object();   // free-form, saved with the model
    // Text models: tokenizer settings and vocabulary (see tokenizer.h); null otherwise.
    json::Value tokenizer_config;

private:
    bool softmax_cce() const;

    std::vector<std::unique_ptr<Layer>> layers_;
    std::vector<std::vector<int>> inputs_;   // per layer; empty = previous layer
    std::unique_ptr<Loss> loss_;
    std::unique_ptr<Optimizer> optimizer_;
    std::unique_ptr<Accuracy> accuracy_;
    Shape input_shape_;

    std::vector<Tensor> acts_;    // acts_[i] = output of layer i
    Tensor grad_a_, grad_b_;      // ping-pong gradient buffers
    Tensor batch_x_, batch_y_;
    bool accuracy_ready_ = false;   // accuracy_->init() ran on the training targets
};

}  // namespace nn
