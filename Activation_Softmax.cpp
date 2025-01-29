#ifndef ACTIVATION_SOFTMAX_CPP
#define ACTIVATION_SOFTMAX_CPP

#include "matrixwrapper.h"
#include <iostream>

class Activation_Softmax {
    public:
        MatrixWrapper output;
        MatrixWrapper dinputs;
        MatrixWrapper inputs;
        
        void forward(MatrixWrapper inputs) {
            // Store inputs (if needed)
            this->inputs = inputs;
            
            // Get unnormalized probabilities
            // In Python: exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
            MatrixWrapper max_values = inputs.max(1);  // axis=1 for row-wise max
            MatrixWrapper exp_values = inputs.subtract(max_values).exp();
            
            // Normalize them for each sample
            // In Python: probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
            MatrixWrapper sum_values = exp_values.sum(1, 0.0);
            output = exp_values / sum_values;
        }

        void backward(MatrixWrapper dvalues) {
            // Create uninitialized array of same shape as dvalues
            dinputs = MatrixWrapper(dvalues.getRows(), dvalues.getCols(), 0.0);

            // Enumerate through samples
            for (int i = 0; i < output.getRows(); i++) {
                // Get output and gradient for current sample
                MatrixWrapper single_output = output.getRow(i);
                MatrixWrapper single_dvalues = dvalues.getRow(i);

                // Reshape single_output to column vector (N x 1)
                single_output = single_output.reshape({single_output.getCols(), 1}, 'C');

                // Calculate Jacobian matrix
                // In Python: jacobian_matrix = np.diagflat(single_output) - np.dot(single_output, single_output.T)
                
                // Create diagonal matrix
                int size = single_output.getRows();
                MatrixWrapper diagonal = MatrixWrapper::eye(size, size);
                for(int j = 0; j < size; j++) {
                    diagonal.setItem(j, j, single_output.getItem(j, 0));
                }

                // Calculate outer product
                MatrixWrapper outer_product = single_output.dot(single_output.transpose());
                
                // Calculate Jacobian
                MatrixWrapper jacobian_matrix = diagonal - outer_product;

                // Calculate sample-wise gradient
                MatrixWrapper sample_gradient = jacobian_matrix.dot(single_dvalues.reshape({size, 1}, 'C'));

                // Store the gradient
                for(int j = 0; j < size; j++) {
                    dinputs.setItem(i, j, sample_gradient.getItem(j, 0));
                }
            }
        }
};

#endif