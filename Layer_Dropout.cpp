#include "Layer_Dropout.h"

   Layer_Dropout::Layer_Dropout(double dropout_rate) {
       // Store inverted rate (success rate)
       rate = 1.0 - dropout_rate;
   }

   void Layer_Dropout::forward(MatrixWrapper inputs) {
       // Save inputs
       this->inputs = inputs;

       // Generate binary dropout mask using randomBinomial
       binary_mask = binary_mask.randomBinomial(inputs.getRows(), inputs.getCols());

       // Scale mask by inverted dropout rate
       binary_mask = binary_mask / rate;

       // Apply mask to create output
       output = inputs.multiply(binary_mask);
   }

   void Layer_Dropout::backward(MatrixWrapper dvalues) {
       // Gradient on values
       dinputs = dvalues.multiply(binary_mask);
   }

MatrixWrapper Layer_Dropout::predictions(const MatrixWrapper& outputs) const {
    return outputs;
}