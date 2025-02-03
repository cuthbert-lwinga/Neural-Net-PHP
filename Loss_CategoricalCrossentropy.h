#ifndef LOSS_CATEGORICAL_CROSSENTROPY_H
#define LOSS_CATEGORICAL_CROSSENTROPY_H

#include "Loss.h"
#include "layer_dense.h"
#include <vector>

class Loss_CategoricalCrossentropy : public Loss {
public:

    double regularization_loss(const layer_dense& layer);
    MatrixWrapper forward(const MatrixWrapper& y_pred, const MatrixWrapper& y_true) override;
    void backward(const MatrixWrapper& dvalues, const MatrixWrapper& y_true) override;

    std::unique_ptr<Loss> clone() const override{
      return std::make_unique<Loss_CategoricalCrossentropy>(*this);
    }
 
};

#endif // LOSS_CATEGORICAL_CROSSENTROPY_H