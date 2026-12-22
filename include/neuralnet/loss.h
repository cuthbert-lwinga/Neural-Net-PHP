// Loss functions. compute() returns the mean loss over the batch and, when asked, the
// gradient dL/dpred (already divided by the batch size).
#pragma once

#include "neuralnet/tensor.h"

#include <memory>
#include <string>
#include <vector>

namespace nn {

class Loss {
public:
    virtual ~Loss() = default;
    virtual std::string type() const = 0;
    virtual double compute(const Tensor& pred, const Tensor& target, Tensor* grad) const = 0;
    virtual std::unique_ptr<Loss> clone() const = 0;
};

// For class probabilities (after Softmax). Targets can be class ids [N] or [N, 1],
// or one-hot [N, classes].
class CategoricalCrossentropy : public Loss {
public:
    std::string type() const override { return "categorical_crossentropy"; }
    double compute(const Tensor& pred, const Tensor& target, Tensor* grad) const override;
    std::unique_ptr<Loss> clone() const override { return std::make_unique<CategoricalCrossentropy>(*this); }

    // Softmax followed by this loss has a simple combined gradient: (probs - one_hot) / N,
    // taken with respect to the values that went into the softmax. Faster and more stable.
    void softmax_gradient(const Tensor& probs, const Tensor& target, Tensor& d_logits) const;

    // Class id for each row of target (sparse or one-hot).
    static std::vector<int64_t> labels(const Tensor& target, int64_t rows, int64_t classes);
};

// For independent yes/no outputs (after Sigmoid). Targets are 0/1, same shape as pred.
class BinaryCrossentropy : public Loss {
public:
    std::string type() const override { return "binary_crossentropy"; }
    double compute(const Tensor& pred, const Tensor& target, Tensor* grad) const override;
    std::unique_ptr<Loss> clone() const override { return std::make_unique<BinaryCrossentropy>(*this); }
};

class MeanSquaredError : public Loss {
public:
    std::string type() const override { return "mean_squared_error"; }
    double compute(const Tensor& pred, const Tensor& target, Tensor* grad) const override;
    std::unique_ptr<Loss> clone() const override { return std::make_unique<MeanSquaredError>(*this); }
};

class MeanAbsoluteError : public Loss {
public:
    std::string type() const override { return "mean_absolute_error"; }
    double compute(const Tensor& pred, const Tensor& target, Tensor* grad) const override;
    std::unique_ptr<Loss> clone() const override { return std::make_unique<MeanAbsoluteError>(*this); }
};

}  // namespace nn
