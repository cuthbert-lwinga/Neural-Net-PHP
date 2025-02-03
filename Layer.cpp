#ifndef LAYER_CPP
#define LAYER_CPP
#include "matrixwrapper.h"
#include "Layer.h"

void Layer::forward(MatrixWrapper inputs) {
    // Default implementation
}

void Layer::backward(MatrixWrapper inputs) {
    // Default implementation
}

MatrixWrapper predictions(const MatrixWrapper& outputs) {
    // Default implementation
    return outputs;
}

#endif