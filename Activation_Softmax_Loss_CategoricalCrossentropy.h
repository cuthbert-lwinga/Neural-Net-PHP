#ifndef ACTIVATION_SOFTMAX_LOSS_CATEGORICALCROSSENTROPY_H
#define ACTIVATION_SOFTMAX_LOSS_CATEGORICALCROSSENTROPY_H

#include "Activation_Softmax.h"
#include "Loss_CategoricalCrossentropy.h"
#include "matrixwrapper.h"
#include "Layer.h"
#include <vector>

class Activation_Softmax_Loss_CategoricalCrossentropy : public Layer {
public:
    Activation_Softmax activation;
    Loss_CategoricalCrossentropy loss;
    // Calculate regularization loss for a dense layer
    double calculate_regularization_loss(const layer_dense& layer);
    
    // Implement pure virtual functions from Layer
    void forward(MatrixWrapper inputs) override {
        // Store the input
        this->inputs = inputs;
        activation.forward(inputs);
        this->output = activation.output;
    }

    void backward(MatrixWrapper inputs) override {
        this->dinputs = inputs;
    }

    // Forward pass
    double forward(MatrixWrapper inputs, MatrixWrapper y_true);

    // Backward pass
    void backward(MatrixWrapper dvalues, MatrixWrapper y_true);

    std::unique_ptr<Layer> clone() const override {
        return std::make_unique<Activation_Softmax_Loss_CategoricalCrossentropy>(*this);
    }

     MatrixWrapper predictions(const MatrixWrapper& outputs) const override {
        // Use activation's predictions
        return activation.predictions(outputs);
    }
    

};

#endif // ACTIVATION_SOFTMAX_LOSS_CATEGORICALCROSSENTROPY_H