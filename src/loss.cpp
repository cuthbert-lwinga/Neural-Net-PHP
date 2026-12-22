#include "neuralnet/loss.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace nn {

namespace {

constexpr float kEps = 1e-7f;  // keeps log() and division away from 0 and 1

void require_same_shape(const Tensor& pred, const Tensor& target, const char* who) {
    if (pred.rows() != target.rows() || pred.cols() != target.cols())
        throw std::invalid_argument(std::string(who) + ": target " + shape_str(target.shape()) + " does not match prediction " +
                                    shape_str(pred.shape()));
}

}  // namespace

std::vector<int64_t> CategoricalCrossentropy::labels(const Tensor& target, int64_t rows, int64_t classes) {
    if (target.rows() != rows) throw std::invalid_argument("crossentropy: target has " + std::to_string(target.rows()) + " rows, prediction has " + std::to_string(rows));
    std::vector<int64_t> out(static_cast<size_t>(rows));
    if (target.cols() == 1 || target.ndim() == 1) {
        for (int64_t r = 0; r < rows; ++r) {
            float v = target[r];
            int64_t c = static_cast<int64_t>(std::lround(v));
            if (c < 0 || c >= classes || std::fabs(v - static_cast<float>(c)) > 1e-3f)
                throw std::invalid_argument("crossentropy: class id " + std::to_string(v) + " out of range");
            out[static_cast<size_t>(r)] = c;
        }
    } else if (target.cols() == classes) {
        for (int64_t r = 0; r < rows; ++r) {
            Eigen::Index c;
            target.mat().row(r).maxCoeff(&c);
            out[static_cast<size_t>(r)] = c;
        }
    } else {
        throw std::invalid_argument("crossentropy: target " + shape_str(target.shape()) + " is neither class ids nor one-hot for " +
                                    std::to_string(classes) + " classes");
    }
    return out;
}

double CategoricalCrossentropy::compute(const Tensor& pred, const Tensor& target, Tensor* grad) const {
    const int64_t n = pred.rows(), classes = pred.cols();
    if (n == 0) return 0.0;
    const bool one_hot = target.cols() == classes && classes > 1;
    double total = 0.0;
    if (grad) { grad->resize(pred.shape()); grad->zero(); }

    if (one_hot) {
        require_same_shape(pred, target, "crossentropy");
        // Soft or one-hot targets: -sum(t * log p)
        for (int64_t r = 0; r < n; ++r) {
            for (int64_t c = 0; c < classes; ++c) {
                float t = target.at(r, c);
                if (t == 0.0f) continue;
                float p = std::clamp(pred.at(r, c), kEps, 1.0f - kEps);
                total -= t * std::log(p);
                if (grad) grad->at(r, c) = -t / p / static_cast<float>(n);
            }
        }
    } else {
        std::vector<int64_t> y = labels(target, n, classes);
        for (int64_t r = 0; r < n; ++r) {
            int64_t c = y[static_cast<size_t>(r)];
            float p = std::clamp(pred.at(r, c), kEps, 1.0f - kEps);
            total -= std::log(p);
            if (grad) grad->at(r, c) = -1.0f / p / static_cast<float>(n);
        }
    }
    return total / static_cast<double>(n);
}

void CategoricalCrossentropy::softmax_gradient(const Tensor& probs, const Tensor& target, Tensor& d_logits) const {
    const int64_t n = probs.rows(), classes = probs.cols();
    d_logits = probs;
    if (target.cols() == classes && classes > 1) {
        require_same_shape(probs, target, "crossentropy");
        d_logits.arr() -= target.arr();
    } else {
        std::vector<int64_t> y = labels(target, n, classes);
        for (int64_t r = 0; r < n; ++r) d_logits.at(r, y[static_cast<size_t>(r)]) -= 1.0f;
    }
    if (n > 0) d_logits.arr() /= static_cast<float>(n);
}

double BinaryCrossentropy::compute(const Tensor& pred, const Tensor& target, Tensor* grad) const {
    require_same_shape(pred, target, "binary_crossentropy");
    const int64_t n = pred.rows(), outputs = pred.cols();
    if (n == 0) return 0.0;
    Eigen::ArrayXf p = pred.arr().max(kEps).min(1.0f - kEps);
    auto t = target.arr();
    double total = -(t * p.log() + (1.0f - t) * (1.0f - p).log()).cast<double>().sum();
    if (grad) {
        grad->resize(pred.shape());
        grad->arr() = -(t / p - (1.0f - t) / (1.0f - p)) / static_cast<float>(outputs * n);
    }
    return total / static_cast<double>(outputs * n);
}

double MeanSquaredError::compute(const Tensor& pred, const Tensor& target, Tensor* grad) const {
    require_same_shape(pred, target, "mean_squared_error");
    const int64_t n = pred.rows(), outputs = pred.cols();
    if (n == 0) return 0.0;
    Eigen::ArrayXf diff = target.arr() - pred.arr();
    if (grad) {
        grad->resize(pred.shape());
        grad->arr() = -2.0f * diff / static_cast<float>(outputs * n);
    }
    return diff.square().cast<double>().sum() / static_cast<double>(outputs * n);
}

double MeanAbsoluteError::compute(const Tensor& pred, const Tensor& target, Tensor* grad) const {
    require_same_shape(pred, target, "mean_absolute_error");
    const int64_t n = pred.rows(), outputs = pred.cols();
    if (n == 0) return 0.0;
    Eigen::ArrayXf diff = pred.arr() - target.arr();
    if (grad) {
        grad->resize(pred.shape());
        grad->arr() = diff.sign() / static_cast<float>(outputs * n);
    }
    return diff.abs().cast<double>().sum() / static_cast<double>(outputs * n);
}

}  // namespace nn
