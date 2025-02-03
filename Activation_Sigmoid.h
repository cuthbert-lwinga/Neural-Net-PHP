#ifndef ACTIVATION_SIGMOID_H
#define ACTIVATION_SIGMOID_H

#include "Layer.h"
#include "matrixwrapper.h"

class Activation_Sigmoid : public Layer {
public:
    void forward(MatrixWrapper inputs) override;
    void backward(MatrixWrapper dvalues) override;
    MatrixWrapper predictions(const MatrixWrapper& outputs) const override;
        std::unique_ptr<Layer> clone() const override {
        return std::make_unique<Activation_Sigmoid>(*this);
    }
};

#endif // ACTIVATION_SIGMOID_H