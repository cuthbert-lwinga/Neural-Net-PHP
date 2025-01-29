#ifndef LAYER_DROPOUT_H
#define LAYER_DROPOUT_H

#include "matrixwrapper.h"

class Layer_Dropout {
public:
   double rate;
   MatrixWrapper inputs;
   MatrixWrapper binary_mask;
   MatrixWrapper output;
   MatrixWrapper dinputs;

   Layer_Dropout(double dropout_rate) {
       // Store inverted rate (success rate)
       rate = 1.0 - dropout_rate;
   }

   void forward(MatrixWrapper inputs) {
       // Save inputs
       this->inputs = inputs;

       // Generate binary dropout mask using randomBinomial
       binary_mask = binary_mask.randomBinomial(inputs.getRows(), inputs.getCols());

       // Scale mask by inverted dropout rate
       binary_mask = binary_mask / rate;

       // Apply mask to create output
       output = inputs.multiply(binary_mask);
   }

   void backward(MatrixWrapper dvalues) {
       // Gradient on values
       dinputs = dvalues.multiply(binary_mask);
   }
};

#endif