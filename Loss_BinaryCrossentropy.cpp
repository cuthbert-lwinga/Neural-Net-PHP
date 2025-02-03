#include "Loss_BinaryCrossentropy.h"

   MatrixWrapper Loss_BinaryCrossentropy::forward(const MatrixWrapper& y_pred, const MatrixWrapper& y_true) {
       // Clip predictions to prevent division by 0
       MatrixWrapper y_pred_clipped = y_pred.clip(1e-7, 1 - 1e-7);
       
       // Calculate sample-wise loss
       // -(y_true * log(y_pred) + (1-y_true) * log(1-y_pred))
       MatrixWrapper term1 = y_true.multiply(y_pred_clipped.log());
       MatrixWrapper term2 = (MatrixWrapper::ones_like(y_true) - y_true)
                            .multiply((MatrixWrapper::ones_like(y_pred_clipped) - y_pred_clipped).log());
       
       MatrixWrapper sample_losses = (term1 + term2) * (-1.0);
       
       // Average loss across outputs 
       return sample_losses.mean(-1, ""); // axis=-1 for mean across last dimension
   }

   void Loss_BinaryCrossentropy::backward(const MatrixWrapper& dvalues, const MatrixWrapper& y_true) {
       // Get dimensions
       int samples = dvalues.getRows();
       int outputs = dvalues.getCols();

       // Clip values to prevent division by 0
       MatrixWrapper clipped_dvalues = dvalues.clip(1e-7, 1 - 1e-7);

       // Calculate gradient
       // -(y_true/clipped_dvalues - (1-y_true)/(1-clipped_dvalues))
       MatrixWrapper term1 = y_true / clipped_dvalues;
       MatrixWrapper term2 = (MatrixWrapper::ones_like(y_true) - y_true) / 
                           (MatrixWrapper::ones_like(clipped_dvalues) - clipped_dvalues);
       
       dinputs = (term1 - term2) * (-1.0) / outputs;
       
       // Normalize gradient
       dinputs = dinputs / samples;
   }
