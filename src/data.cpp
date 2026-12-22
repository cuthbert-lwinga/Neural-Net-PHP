#include "neuralnet/data.h"

#include "neuralnet/random.h"

#include <cmath>
#include <random>
#include <stdexcept>

namespace nn::data {

std::pair<Tensor, Tensor> spiral(int64_t samples, int classes) {
    if (classes < 1 || samples < classes) throw std::invalid_argument("spiral: need at least one sample per class");
    const int64_t per_class = samples / classes;
    const int64_t total = per_class * classes;
    Tensor X({total, 2});
    Tensor y({total});
    std::normal_distribution<float> noise(0.0f, 1.0f);
    for (int c = 0; c < classes; ++c) {
        for (int64_t i = 0; i < per_class; ++i) {
            const int64_t row = c * per_class + i;
            const float r = static_cast<float>(i) / static_cast<float>(per_class);
            const float t = static_cast<float>(c) * 4.0f + r * 4.0f + noise(rng()) * 0.2f;
            X.at(row, 0) = r * std::sin(t * 2.5f);
            X.at(row, 1) = r * std::cos(t * 2.5f);
            y[row] = static_cast<float>(c);
        }
    }
    return {std::move(X), std::move(y)};
}

std::pair<Tensor, Tensor> sine(int64_t samples) {
    if (samples < 1) throw std::invalid_argument("sine: need at least one sample");
    Tensor X({samples, 1});
    Tensor y({samples, 1});
    for (int64_t i = 0; i < samples; ++i) {
        const float x = static_cast<float>(i) / static_cast<float>(samples);
        X[i] = x;
        y[i] = std::sin(2.0f * static_cast<float>(M_PI) * x);
    }
    return {std::move(X), std::move(y)};
}

}  // namespace nn::data
