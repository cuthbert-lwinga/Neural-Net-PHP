#include "Activation_ReLU.h"

void Activation_ReLU::forward(MatrixWrapper inputs) {
    // Store inputs and apply ReLU
    this->inputs = inputs;
    output = inputs.relu(0.0, 0.0);
}

void Activation_ReLU::backward(MatrixWrapper dvalues) {
    // Create a copy of dvalues 
    this->dinputs = dvalues;
    
    // Apply mask using ReLU - where inputs <= 0, set gradient to 0
    MatrixWrapper mask = this->inputs.relu(0.0, 0.0).sign();
    this->dinputs = dinputs.multiplyElementwise(mask);
}

// Predictions implementation
MatrixWrapper Activation_ReLU::predictions(const MatrixWrapper& outputs) const {
    // For ReLU activation, return outputs directly
    // (typically used in hidden layers, not final output)
    return outputs;
}