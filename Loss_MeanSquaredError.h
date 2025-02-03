#ifndef LOSS_MEAN_SQUARED_ERROR_H
#define LOSS_MEAN_SQUARED_ERROR_H

#include "Loss.h"

class Loss_MeanSquaredError : public Loss {
public:
   MatrixWrapper forward(const MatrixWrapper& y_pred, const MatrixWrapper& y_true);

   void backward(const MatrixWrapper& dvalues, const MatrixWrapper& y_true) override;

    std::unique_ptr<Loss> clone() const override {
      return std::make_unique<Loss_MeanSquaredError>(*this);
    }

};

#endif