#include "neuralnet/accuracy.h"

#include "neuralnet/loss.h"

#include <cmath>
#include <stdexcept>

namespace nn {

std::pair<int64_t, int64_t> CategoricalAccuracy::count(const Tensor& pred, const Tensor& target) const {
    const int64_t n = pred.rows(), classes = pred.cols();
    std::vector<int64_t> y = CategoricalCrossentropy::labels(target, n, classes);
    int64_t correct = 0;
    for (int64_t r = 0; r < n; ++r) {
        Eigen::Index best;
        pred.mat().row(r).maxCoeff(&best);
        if (best == y[static_cast<size_t>(r)]) ++correct;
    }
    return {correct, n};
}

std::pair<int64_t, int64_t> BinaryAccuracy::count(const Tensor& pred, const Tensor& target) const {
    if (pred.size() != target.size()) throw std::invalid_argument("binary accuracy: target size does not match prediction");
    auto hits = ((pred.arr() > threshold_).cast<float>() == target.arr()).count();
    return {static_cast<int64_t>(hits), pred.size()};
}

void RegressionAccuracy::init(const Tensor& targets) {
    if (targets.size() == 0) { precision_ = 0.0f; return; }
    double mean = targets.arr().cast<double>().mean();
    double var = (targets.arr().cast<double>() - mean).square().mean();
    precision_ = static_cast<float>(std::sqrt(var) / divisor_);
}

std::pair<int64_t, int64_t> RegressionAccuracy::count(const Tensor& pred, const Tensor& target) const {
    if (pred.size() != target.size()) throw std::invalid_argument("regression accuracy: target size does not match prediction");
    if (precision_ < 0.0f) throw std::logic_error("regression accuracy: init() was not called with the targets");
    auto hits = ((pred.arr() - target.arr()).abs() < precision_).count();
    return {static_cast<int64_t>(hits), pred.size()};
}

}  // namespace nn
