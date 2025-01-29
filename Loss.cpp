#ifndef LOSS_CPP
#define LOSS_CPP

#include "matrixwrapper.h"

class Loss {
public:
    virtual ~Loss() = default;  // Virtual destructor for base class
    
    // Pure virtual forward function that derived classes must implement
    virtual MatrixWrapper forward(const MatrixWrapper& output, const MatrixWrapper& y) = 0;
    
    // Calculate method that uses the forward method
    double calculate(const MatrixWrapper& output, const MatrixWrapper& y) {
        // Calculate sample losses using forward (implemented by derived classes)
        MatrixWrapper sample_losses = forward(output, y);
        
        // Calculate mean loss
        // Use mean() with axis=-1 to get overall mean
        MatrixWrapper mean_loss = sample_losses.mean(-1);
        
        // Return the scalar value
        return mean_loss.getItem(0, 0);
    }
};

#endif // LOSS_H