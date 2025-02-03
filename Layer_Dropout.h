#ifndef LAYER_DROPOUT_H
#define LAYER_DROPOUT_H

#include "matrixwrapper.h"
#include "Layer.h"

class Layer_Dropout : public Layer {
private:
    MatrixWrapper binary_mask;
    double rate;

public:
    explicit Layer_Dropout(double dropout_rate);
    void forward(MatrixWrapper inputs) override;
    void backward(MatrixWrapper dvalues) override;
    virtual MatrixWrapper predictions(const MatrixWrapper& outputs) const override;

    std::unique_ptr<Layer> clone() const  {
        return std::make_unique<Layer_Dropout>(*this);
    }

};

#endif // LAYER_DROPOUT_H