#ifndef LOSS_H
#define LOSS_H

#include "matrixwrapper.h"
#include "layer_dense.h"
#include <vector>
#include <utility>  // For std::pair

class Layer;  // Forward declaration

class Loss {
protected:
    std::vector<Layer*> trainable_layers;
    double accumulated_sum = 0.0;
    int accumulated_count = 0;

public:
    
    MatrixWrapper dinputs;
    
    virtual ~Loss() = default;
    
    // Pure virtual forward pass - must be implemented by derived classes
    virtual MatrixWrapper forward(const MatrixWrapper& output, const MatrixWrapper& y) = 0;
    
    virtual void backward(const MatrixWrapper& output, const MatrixWrapper& y) = 0;

    virtual std::unique_ptr<Loss> clone() const = 0;

    // Combined loss calculation with optional regularization
    std::pair<double, double> calculate(const MatrixWrapper& output, 
                                      const MatrixWrapper& y, 
                                      bool include_regularization = false);
    
    // Accumulated loss with optional regularization
    std::pair<double, double> calculate_accumulated(bool include_regularization = false);
    
    // Reset accumulated values
    void new_pass();
    
    // Set trainable layers
    void remember_trainable_layers(const std::vector<Layer*>& layers);


};

#endif // LOSS_H