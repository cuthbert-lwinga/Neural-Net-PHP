#ifndef ACTIVATION_LINEAR_H
#define ACTIVATION_LINEAR_H

#include "Layer.h"
#include "matrixwrapper.h"

class Activation_Linear : public Layer {
public:
    void forward(MatrixWrapper inputs) override;
    void backward(MatrixWrapper dvalues) override;
    MatrixWrapper predictions(const MatrixWrapper& outputs) const override;

};

#endif // ACTIVATION_LINEAR_H