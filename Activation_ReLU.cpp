#ifndef ACTIVATION_RELU_CPP
#define ACTIVATION_RELU_CPP
#include "matrixwrapper.h"

class Activation_ReLU {
private:
    MatrixWrapper inputs;

public:
    MatrixWrapper output;
    MatrixWrapper dinputs;

    void forward(MatrixWrapper inputs) {
        // Store inputs and apply ReLU
        this->inputs = inputs;
        output = inputs.relu(0.0, 0.0);
    }

    void backward(MatrixWrapper dvalues) {
        // Create a copy of dvalues 
        this->dinputs = dvalues;
        
        // Apply mask using ReLU - where inputs <= 0, set gradient to 0
        // inputs.relu(0.0, 0.0) creates a mask where 
        // values > 0 stay same, values <= 0 become 0
        //this->dinputs = inputs.relu(0, 0).sign().multiply(dinputs);
        MatrixWrapper mask = this->inputs.relu(0.0, 0.0).sign();
        this->dinputs = dinputs.multiplyElementwise(mask);
        
    }
};

#endif // ACTIVATION_RELU_CPP