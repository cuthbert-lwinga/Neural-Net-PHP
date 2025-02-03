#ifndef ACTIVATION_SOFTMAX_H
#define ACTIVATION_SOFTMAX_H

#include "matrixwrapper.h"
#include "Layer.h"
#include <iostream>

class Activation_Softmax : public Layer {
public:
    void forward(MatrixWrapper inputs) override;
    void backward(MatrixWrapper dvalues) override;
    MatrixWrapper predictions(const MatrixWrapper& outputs) const override;
    std::unique_ptr<Layer> clone() const  {
        return std::make_unique<Activation_Softmax>(*this);
    }
};

#endif // ACTIVATION_SOFTMAX_H