// Accuracy metrics: count how many predictions are right.
#pragma once

#include "neuralnet/tensor.h"

#include <memory>
#include <string>
#include <utility>

namespace nn {

class Accuracy {
public:
    virtual ~Accuracy() = default;
    virtual std::string type() const = 0;
    // Called once with all training targets before training (regression uses it).
    virtual void init(const Tensor& /*targets*/) {}
    // {correct, total} for one batch.
    virtual std::pair<int64_t, int64_t> count(const Tensor& pred, const Tensor& target) const = 0;
    virtual std::unique_ptr<Accuracy> clone() const = 0;
};

// Highest-scoring class equals the target class (ids or one-hot).
class CategoricalAccuracy : public Accuracy {
public:
    std::string type() const override { return "categorical"; }
    std::pair<int64_t, int64_t> count(const Tensor& pred, const Tensor& target) const override;
    std::unique_ptr<Accuracy> clone() const override { return std::make_unique<CategoricalAccuracy>(*this); }
};

// Each output above the threshold counts as 1; compared with 0/1 targets.
class BinaryAccuracy : public Accuracy {
public:
    explicit BinaryAccuracy(float threshold = 0.5f) : threshold_(threshold) {}
    std::string type() const override { return "binary"; }
    std::pair<int64_t, int64_t> count(const Tensor& pred, const Tensor& target) const override;
    std::unique_ptr<Accuracy> clone() const override { return std::make_unique<BinaryAccuracy>(*this); }
private:
    float threshold_;
};

// Within std(targets) / divisor of the target counts as right.
class RegressionAccuracy : public Accuracy {
public:
    explicit RegressionAccuracy(double divisor = 250.0) : divisor_(divisor) {}
    std::string type() const override { return "regression"; }
    void init(const Tensor& targets) override;
    std::pair<int64_t, int64_t> count(const Tensor& pred, const Tensor& target) const override;
    std::unique_ptr<Accuracy> clone() const override { return std::make_unique<RegressionAccuracy>(*this); }
private:
    double divisor_;
    float precision_ = -1.0f;
};

}  // namespace nn
