#include "Activation_Sigmoid.h"

void Activation_Sigmoid::forward(MatrixWrapper inputs) {
    // Save input
    this->inputs = inputs;
    // Calculate output of the sigmoid function: 1/(1 + e^-x)
    output = MatrixWrapper::ones_like(inputs) / 
            (MatrixWrapper::ones_like(inputs) + (inputs*-1.0).exp());
}

void Activation_Sigmoid::backward(MatrixWrapper dvalues) {
    // Derivative = sigmoid(x) * (1 - sigmoid(x))
    // output * (1 - output) * dvalues
    dinputs = output.multiply(
                (MatrixWrapper::ones_like(output) - output)
              ).multiply(dvalues);
}

MatrixWrapper Activation_Sigmoid::predictions(const MatrixWrapper& outputs) const {
  return outputs.relu(0.5,0).sign().abs();
}