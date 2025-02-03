#ifndef LAYER_H
#define LAYER_H
#include "matrixwrapper.h"

class Layer {
    public:
        Layer* prev;
        Layer* next;
        MatrixWrapper inputs;
        MatrixWrapper weights;
        MatrixWrapper biases;
        MatrixWrapper output;
        // Gradients
        MatrixWrapper dinputs;
        MatrixWrapper dweights;
        MatrixWrapper dbiases;
        MatrixWrapper doutput;

        virtual ~Layer() = default;
        virtual void forward(MatrixWrapper inputs) = 0;  // Make pure virtual
        virtual void backward(MatrixWrapper inputs) = 0; // Make pure virtual
        virtual MatrixWrapper predictions(const MatrixWrapper& outputs) const = 0;
        virtual std::unique_ptr<Layer> clone() const = 0;
        
};

#endif