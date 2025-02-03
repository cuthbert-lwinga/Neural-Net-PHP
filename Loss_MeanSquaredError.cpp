#include "Loss_MeanSquaredError.h"


   MatrixWrapper Loss_MeanSquaredError::forward(const MatrixWrapper& y_pred, const MatrixWrapper& y_true) {
       // Calculate loss using (y_true - y_pred)^2
       MatrixWrapper diff = y_true - y_pred;
       MatrixWrapper squared = diff.multiply(diff);  // element-wise square
       
       // Mean across outputs (axis=-1)
       return squared.mean(-1, "");
   }

   void Loss_MeanSquaredError::backward(const MatrixWrapper& dvalues, const MatrixWrapper& y_true) {
       // Get dimensions
       int samples = dvalues.getRows();
       int outputs = dvalues.getCols();

       // Gradient on values: -2 * (y_true - dvalues) / outputs
       dinputs = (y_true - dvalues) * (-2.0 / outputs);

       // Normalize gradient
       dinputs = dinputs / samples;
   }
