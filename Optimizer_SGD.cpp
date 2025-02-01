#include "Optimizer_SGD.h"

    void Optimizer_SGD::pre_update_params() {
        if (decay != 0.0) {
            current_learning_rate = learning_rate * (1.0 / (1.0 + decay * iterations));
        }
    }

    void Optimizer_SGD::update_params(layer_dense& layer) {
        if (momentum) {
            // Initialize momentum arrays if they don't exist
            if (!layer.has_momentums) {
                layer.weight_momentums = MatrixWrapper::zeros_like(layer.weights);
                layer.bias_momentums = MatrixWrapper::zeros_like(layer.biases);
                layer.has_momentums = true;
            }

            // Calculate weight updates with momentum
            MatrixWrapper weight_updates = 
                (layer.weight_momentums * momentum) - 
                (layer.dweights * current_learning_rate);
            layer.weight_momentums = weight_updates;

            // Calculate bias updates with momentum
            MatrixWrapper bias_updates = 
                (layer.bias_momentums * momentum) - 
                (layer.dbiases * current_learning_rate);
            layer.bias_momentums = bias_updates;

            // Apply updates
            layer.weights = layer.weights + weight_updates;
            layer.biases = layer.biases + bias_updates;
        }
        else {
            // Vanilla SGD updates
            MatrixWrapper weight_updates = layer.dweights * (-current_learning_rate);
            MatrixWrapper bias_updates = layer.dbiases * (-current_learning_rate);

            layer.weights = layer.weights + weight_updates;
            layer.biases = layer.biases + bias_updates;
        }
    }

    void Optimizer_SGD::post_update_params() {
        iterations++;
    }
