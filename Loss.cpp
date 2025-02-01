#include "Loss.h"
#include "layer_dense.h"
#include <stdexcept>

// Combined loss calculation with optional regularization
std::pair<double, double> Loss::calculate(const MatrixWrapper& output, 
                                        const MatrixWrapper& y, 
                                        bool include_regularization) {
    // Calculate sample losses using forward pass
    MatrixWrapper sample_losses = forward(output, y);
    
    // Calculate mean data loss (axis=-1 for global mean)
    double data_loss = sample_losses.mean(-1).getItem(0, 0);
    
    // Update accumulated values (axis=-1 for global sum)
    accumulated_sum += sample_losses.sum(-1,0.0).getItem(0, 0);
    accumulated_count += sample_losses.getRows();

    if (!include_regularization) {
        return {data_loss, 0.0};
    }

    // Calculate total regularization loss
    double reg_loss = 0.0;
    Eigen::MatrixXd empty_where;  // Empty matrix for default "where" condition
    
    for (Layer* layer : trainable_layers) {
        if (auto* dense_layer = dynamic_cast<layer_dense*>(layer)) {
            // Use axis=-1 for full sum with proper empty where matrix
            if (dense_layer->weight_regularizer_l1 > 0) {
                reg_loss += dense_layer->weight_regularizer_l1 * 
                          dense_layer->weights.abs().sum(-1, 0.0, empty_where).getItem(0, 0);
            }
            
            if (dense_layer->weight_regularizer_l2 > 0) {
                reg_loss += dense_layer->weight_regularizer_l2 * 
                          dense_layer->weights.pow(2).sum(-1, 0.0, empty_where).getItem(0, 0);
            }
            
            if (dense_layer->bias_regularizer_l1 > 0) {
                reg_loss += dense_layer->bias_regularizer_l1 * 
                          dense_layer->biases.abs().sum(-1, 0.0, empty_where).getItem(0, 0);
            }
            
            if (dense_layer->bias_regularizer_l2 > 0) {
                reg_loss += dense_layer->bias_regularizer_l2 * 
                          dense_layer->biases.pow(2).sum(-1, 0.0, empty_where).getItem(0, 0);
            }
        }
    }
    
    return {data_loss, reg_loss};
}

// Accumulated loss calculation
std::pair<double, double> Loss::calculate_accumulated(bool include_regularization) {
    if (accumulated_count == 0) {
        throw std::runtime_error("No accumulated loss data available");
    }
    
    double data_loss = accumulated_sum / accumulated_count;
    
    if (!include_regularization) {
        return {data_loss, 0.0};
    }

    // Recalculate regularization loss using current parameters
    double reg_loss = 0.0;
    Eigen::MatrixXd empty_where;
    
    for (Layer* layer : trainable_layers) {
        if (auto* dense_layer = dynamic_cast<layer_dense*>(layer)) {
            if (dense_layer->weight_regularizer_l1 > 0) {
                reg_loss += dense_layer->weight_regularizer_l1 * 
                          dense_layer->weights.abs().sum(-1, 0.0, empty_where).getItem(0, 0);
            }
            if (dense_layer->weight_regularizer_l2 > 0) {
                reg_loss += dense_layer->weight_regularizer_l2 * 
                          dense_layer->weights.pow(2).sum(-1, 0.0, empty_where).getItem(0, 0);
            }
            if (dense_layer->bias_regularizer_l1 > 0) {
                reg_loss += dense_layer->bias_regularizer_l1 * 
                          dense_layer->biases.abs().sum(-1, 0.0, empty_where).getItem(0, 0);
            }
            if (dense_layer->bias_regularizer_l2 > 0) {
                reg_loss += dense_layer->bias_regularizer_l2 * 
                          dense_layer->biases.pow(2).sum(-1, 0.0, empty_where).getItem(0, 0);
            }
        }
    }
    
    return {data_loss, reg_loss};
}

// Reset accumulated values
void Loss::new_pass() {
    accumulated_sum = 0.0;
    accumulated_count = 0;
}

// Set trainable layers
void Loss::remember_trainable_layers(const std::vector<Layer*>& layers) {
    trainable_layers = layers;
}