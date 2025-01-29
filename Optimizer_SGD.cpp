#ifndef OPTIMIZER_SGD_CPP
#define OPTIMIZER_SGD_CPP

#include "layer_dense.h"
#include "matrixwrapper.h"

class Optimizer_SGD {
private:
    double learning_rate;
    double current_learning_rate;
    double decay;
    double momentum;
    int iterations;

public:
    // Constructor with default values
    Optimizer_SGD(double learning_rate = 1.0, double decay = 0.0, double momentum = 0.0)
        : learning_rate(learning_rate), 
          current_learning_rate(learning_rate),
          decay(decay),
          momentum(momentum),
          iterations(0) {}

    void pre_update_params() {
        if (decay != 0.0) {
            current_learning_rate = learning_rate * (1.0 / (1.0 + decay * iterations));
        }
    }

    void update_params(layer_dense& layer) {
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

    void post_update_params() {
        iterations++;
    }
};

#endif