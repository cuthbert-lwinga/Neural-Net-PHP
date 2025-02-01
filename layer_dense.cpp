#ifndef LAYERDENCE_CPP
#define LAYERDENSE_CPP
#include "layer_dense.h"

void layer_dense::forward(MatrixWrapper inputs){
    this->inputs = inputs;
    output = inputs.dot(weights).add(biases);
}

void layer_dense::backward(MatrixWrapper dvalues) {
    // Gradients on parameters
    dweights = inputs.transpose().dot(dvalues);
    dbiases = dvalues.sum(0, 0.0);

    // Gradients on regularization
    // L1 on weights
    if (weight_regularizer_l1 > 0.0) {
        MatrixWrapper dL1 = MatrixWrapper::ones_like(weights);
        // Create mask for negative weights and set their gradients to -1
        MatrixWrapper negative_mask = weights.sign();  // Will give -1 for negative, 1 for positive, 0 for zero
        dL1 = (negative_mask + MatrixWrapper::ones_like(weights)) / 2.0;  // Convert to 0s and 1s
        dL1 = dL1 * 2.0 - MatrixWrapper::ones_like(weights);  // Convert to -1s and 1s
        dweights = dweights + (dL1 * weight_regularizer_l1);
    }

    // L2 on weights
    if (weight_regularizer_l2 > 0.0) {
        dweights = dweights + (weights * (2.0 * weight_regularizer_l2));
    }

    // L1 on biases
    if (bias_regularizer_l1 > 0.0) {
        MatrixWrapper dL1 = MatrixWrapper::ones_like(biases);
        // Create mask for negative biases and set their gradients to -1
        MatrixWrapper negative_mask = biases.sign();
        dL1 = (negative_mask + MatrixWrapper::ones_like(biases)) / 2.0;
        dL1 = dL1 * 2.0 - MatrixWrapper::ones_like(biases);
        dbiases = dbiases + (dL1 * bias_regularizer_l1);
    }

    // L2 on biases
    if (bias_regularizer_l2 > 0.0) {
        dbiases = dbiases + (biases * (2.0 * bias_regularizer_l2));
    }

    // Gradient on values
    dinputs = dvalues.dot(weights.transpose());
}

MatrixWrapper layer_dense::predictions(const MatrixWrapper& outputs) const {
    return outputs;
}

#endif // end og cpp definition