#include "Activation_Softmax_Loss_CategoricalCrossentropy.h"

double Activation_Softmax_Loss_CategoricalCrossentropy::calculate_regularization_loss(const layer_dense& layer) {
    return loss.regularization_loss(layer);
}

double Activation_Softmax_Loss_CategoricalCrossentropy::forward(MatrixWrapper inputs, MatrixWrapper y_true) {
    // Output layer's activation function
    activation.forward(inputs);
    
    // Set the output
    output = activation.output;
    
    // Calculate loss value
    MatrixWrapper loss_value = loss.forward(output, y_true);
    
    // Return scalar loss value
    return loss_value.getItem(0, 0);
}

void Activation_Softmax_Loss_CategoricalCrossentropy::backward(MatrixWrapper dvalues, MatrixWrapper y_true) {
    // Number of samples
    int samples = dvalues.getRows();
    
    // Make a copy of dvalues for our gradient
    dinputs = dvalues;

    // If labels are one-hot encoded, turn them into discrete values
    std::vector<int> true_labels;
    
    if (y_true.getCols() > 1) {
        // Convert one-hot to discrete values by finding max index in each row
        std::vector<int> indices = y_true.argmax(1);  // axis=1 for row-wise
        true_labels = indices;
    } else {
        // If labels are already discrete (sparse), convert them to indices
        true_labels.resize(samples);
        for(int i = 0; i < samples; i++) {
            true_labels[i] = static_cast<int>(y_true.getItem(i, 0));
        }
    }

    // Calculate gradient
    for (int i = 0; i < samples; i++) {
        int true_label = true_labels[i];
        dinputs.setItem(i, true_label, dinputs.getItem(i, true_label) - 1.0);
    }
    
    // Normalize gradient
    dinputs = dinputs / double(samples);
}