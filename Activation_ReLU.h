#ifndef ACTIVATION_RELU_H
#define ACTIVATION_RELU_H

#include "Layer.h"
#include "matrixwrapper.h"

class Activation_ReLU : public Layer {
public:
    void forward(MatrixWrapper inputs) override;
    void backward(MatrixWrapper dvalues) override;
    MatrixWrapper predictions(const MatrixWrapper& outputs) const override;
    std::unique_ptr<Layer> clone() const override {
        return std::make_unique<Activation_ReLU>(*this);
    }
    
};

#endif // ACTIVATION_RELU_H