#include "Loss_MeanAbsoluteError.h"


   MatrixWrapper Loss_MeanAbsoluteError::forward(const MatrixWrapper& y_pred, const MatrixWrapper& y_true) {
       // Calculate loss using |y_true - y_pred|
       MatrixWrapper diff = y_true - y_pred;
       MatrixWrapper abs_diff = diff.abs();
       
       // Mean across outputs (axis=-1)
       return abs_diff.mean(-1, "");
   }

   void Loss_MeanAbsoluteError::backward(const MatrixWrapper& dvalues, const MatrixWrapper& y_true) {
       // Get dimensions
       int samples = dvalues.getRows();
       int outputs = dvalues.getCols();

       // Gradient on values: sign(y_true - dvalues) / outputs
       dinputs = (y_true - dvalues).sign() / outputs;

       // Normalize gradient
       dinputs = dinputs / samples;
   }
