#ifndef LOSS_BINARY_CROSSENTROPY_H
#define LOSS_BINARY_CROSSENTROPY_H

#include "Loss.h"
#include "layer_dense.h"

class Loss_BinaryCrossentropy : public Loss {
public:

    MatrixWrapper forward(const MatrixWrapper& y_pred, const MatrixWrapper& y_true) override;
    void backward(const MatrixWrapper& dvalues, const MatrixWrapper& y_true) override;

    std::unique_ptr<Loss> clone() const override {
        return std::make_unique<Loss_BinaryCrossentropy>(*this);
    }
};

#endif // LOSS_BINARY_CROSSENTROPY_H