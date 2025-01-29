#ifndef LOSS_CATEGORICAL_CROSSENTROPY_CPP
#define LOSS_CATEGORICAL_CROSSENTROPY_CPP
#include "layer_dense.h"
#include "Loss.cpp"
#include <vector>

class Loss_CategoricalCrossentropy : public Loss {
public:
    MatrixWrapper dinputs;

    // Add regularization loss calculation
        double regularization_loss(const layer_dense& layer) {
            double reg_loss = 0.0;
            Eigen::MatrixXd empty_where; // Empty matrix for where parameter

            // L1 regularization - weights
            if (layer.weight_regularizer_l1 > 0.0) {
                reg_loss += layer.weight_regularizer_l1 * 
                            layer.weights.abs().sum(-1, 0.0, empty_where).getItem(0,0);
            }

            // L2 regularization - weights  
            if (layer.weight_regularizer_l2 > 0.0) {
                reg_loss += layer.weight_regularizer_l2 * 
                            (layer.weights.multiply(layer.weights)).sum(-1, 0.0, empty_where).getItem(0,0);
            }

            // L1 regularization - biases
            if (layer.bias_regularizer_l1 > 0.0) {
                reg_loss += layer.bias_regularizer_l1 * 
                            layer.biases.abs().sum(-1, 0.0, empty_where).getItem(0,0);
            }

            // L2 regularization - biases
            if (layer.bias_regularizer_l2 > 0.0) {
                reg_loss += layer.bias_regularizer_l2 * 
                            (layer.biases.multiply(layer.biases)).sum(-1, 0.0, empty_where).getItem(0,0);
            }

            return reg_loss;
        }


    MatrixWrapper forward(const MatrixWrapper& y_pred, const MatrixWrapper& y_true) override {
        // Get number of samples
        int samples = y_pred.getRows();
        // Clip the prediction values to prevent division by 0
        MatrixWrapper y_pred_clipped = y_pred.clip(1e-7, 1 - 1e-7);
        // Initialize correct_confidences with proper dimensions
        MatrixWrapper correct_confidences(samples, 1, 0.0);
        
        // Check if y_true is 1D (categorical labels) or 2D (one-hot encoded)
        if (y_true.getCols() == 1) {
            // Categorical labels case
            std::vector<int> sampleIndices(samples);
            for(int i = 0; i < samples; i++) {
                sampleIndices[i] = i;
            }
            
            // Convert y_true to vector of indices
            std::vector<int> classIndices(samples);
            for(int i = 0; i < samples; i++) {
                classIndices[i] = static_cast<int>(y_true.getItem(i, 0));
            }
            
            // Get confidences for true classes
            correct_confidences = y_pred_clipped.selectByIndices(sampleIndices, classIndices);
        }
        else {
            // One-hot encoded case
            correct_confidences = (y_pred_clipped.multiply(y_true)).sum(1, 0.0);
        }
        
        // Calculate negative log likelihoods
        MatrixWrapper negative_log_likelihoods = correct_confidences.log() * (-1.0);  // Using operator* with double
        
        return negative_log_likelihoods;
    }

    void backward(const MatrixWrapper& dvalues, const MatrixWrapper& y_true) { 
        int samples = dvalues.getRows();
        int labels = dvalues.getCols();

        MatrixWrapper y_true_one_hot;
        
        if (y_true.getCols() == 1) {
            y_true_one_hot = MatrixWrapper(samples, labels, 0.0);
            
            for (int i = 0; i < samples; i++) {
                int class_idx = static_cast<int>(y_true.getItem(i, 0));
                y_true_one_hot.setItem(i, class_idx, 1.0); 
            }
        } else {
            y_true_one_hot = y_true;
        }

        // Calculate gradient
        dinputs = (y_true_one_hot/dvalues) * -1.0;
        
        // Normalize gradient  
        dinputs = dinputs / samples;
    }

};

#endif