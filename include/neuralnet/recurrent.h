// Sequence layers (Phase 3). Sequences are [batch, time, features] (PyTorch's batch_first=True).
// Like the convolution layers, these run trained models; training them in C++ isn't supported yet.
#pragma once

#include "neuralnet/layer.h"

namespace nn {

// Token ids -> vectors, PyTorch's Embedding. The input holds whole numbers (as floats)
// in [0, num_embeddings): [batch, ...] -> [batch, ..., embedding_dim].
class Embedding : public Layer {
public:
    Embedding(int64_t num_embeddings, int64_t embedding_dim);
    std::string type() const override { return "embedding"; }
    Shape output_shape(const Shape& input) const override;
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    std::vector<Param> params() override;
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Embedding>(*this); }
    bool supports_training() const override { return false; }

    int64_t num_embeddings() const { return weight.dim(0); }
    int64_t embedding_dim() const { return weight.dim(1); }
    Tensor weight;   // [num_embeddings, embedding_dim]
};

// LSTM, GRU or plain RNN with PyTorch's maths, gate order and weight layout, so exported
// weights are used as they are:
//   weight_ih_l{k}[_reverse] [gates * hidden, input], weight_hh_l{k}[_reverse] [gates * hidden, hidden],
//   bias_ih_l{k}[_reverse], bias_hh_l{k}[_reverse] [gates * hidden]
//   gates: LSTM 4 (i, f, g, o), GRU 3 (r, z, n), RNN 1.
// [batch, time, input] -> [batch, time, hidden * directions], every time step; the state starts
// at zero. Follow with LastStep to keep only the final step.
class Recurrent : public Layer {
public:
    enum class Cell { LSTM, GRU, RNNTanh, RNNReLU };
    Recurrent(Cell cell, int64_t input_size, int64_t hidden_size, int64_t num_layers = 1, bool bidirectional = false);
    static std::unique_ptr<Recurrent> from_config(const std::string& type, const json::Value& e);

    std::string type() const override;
    Shape output_shape(const Shape& input) const override;
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    std::vector<Param> params() override;
    json::Value config() const override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<Recurrent>(*this); }
    bool supports_training() const override { return false; }

    int gates() const { return cell == Cell::LSTM ? 4 : cell == Cell::GRU ? 3 : 1; }
    int directions() const { return bidirectional ? 2 : 1; }

    Cell cell;
    int64_t input_size, hidden_size, num_layers;
    bool bidirectional;
    // Indexed [layer * directions + direction].
    std::vector<Tensor> weight_ih, weight_hh, bias_ih, bias_hh;

private:
    void run_direction(const Tensor& in, Tensor& out, int64_t layer, int direction);
};

// [batch, time, features] -> [batch, features]: the last time step (output[:, -1] in PyTorch).
class LastStep : public Layer {
public:
    std::string type() const override { return "last_step"; }
    Shape output_shape(const Shape& input) const override;
    void forward(const Tensor& x, Tensor& y, bool training) override;
    void backward(const Tensor& dy, Tensor& dx) override;
    std::unique_ptr<Layer> clone() const override { return std::make_unique<LastStep>(*this); }
    bool supports_training() const override { return false; }
};

}  // namespace nn
