// Small synthetic datasets for demos and tests.
#pragma once

#include "neuralnet/tensor.h"

#include <utility>

namespace nn::data {

// Interleaved spirals: X [samples, 2], y [samples] with class ids 0..classes-1.
// samples is rounded down to a multiple of classes.
std::pair<Tensor, Tensor> spiral(int64_t samples, int classes);

// One period of sin(x): X [samples, 1] in [0, 1), y [samples, 1] = sin(2*pi*x).
std::pair<Tensor, Tensor> sine(int64_t samples);

}  // namespace nn::data
