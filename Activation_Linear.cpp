#include "Activation_Linear.h"

void Activation_Linear::forward(MatrixWrapper inputs) {
    // Save input values
    this->inputs = inputs;
    // Just pass through values
    this->output = inputs;
}

void Activation_Linear::backward(MatrixWrapper dvalues) {
    // The derivative is 1.0, so we just copy dvalues
    this->dinputs = dvalues.copy();
}

MatrixWrapper Activation_Linear::predictions(const MatrixWrapper& outputs) const {
    return outputs;
}