#ifndef LAYERDENSE_H
#define LAYERDENSE_H
#include "matrixwrapper.h"
#include "Layer.h"

class layer_dense: public Layer {
    public:
        // MatrixWrapper inputs;
        // MatrixWrapper weights;
        // MatrixWrapper biases;
        // MatrixWrapper output;
        // // Gradients
        // MatrixWrapper dinputs;
        // MatrixWrapper dweights;
        // MatrixWrapper dbiases;
        // MatrixWrapper doutput;
        // Regularization
        double weight_regularizer_l1;
        double weight_regularizer_l2;
        double bias_regularizer_l1;
        double bias_regularizer_l2;
        // for optimization
        bool has_momentums = false;
        MatrixWrapper weight_momentums;
        MatrixWrapper bias_momentums;
        bool has_cache = false;
        MatrixWrapper weight_cache;
        MatrixWrapper bias_cache;
        // For model

        layer_dense(double weight_regularizer_l1 = 0.0, double weight_regularizer_l2 = 0.0,
                   double bias_regularizer_l1 = 0.0, double bias_regularizer_l2 = 0.0){
            weights = MatrixWrapper::random(1, 1, 0.0, 0.01);
            biases = (MatrixWrapper(1, 1, 0.0));
            weight_regularizer_l1 = (weight_regularizer_l1);
            weight_regularizer_l2 = (weight_regularizer_l2);
            bias_regularizer_l1 = (bias_regularizer_l1);
            bias_regularizer_l2 = (bias_regularizer_l2);
}
        layer_dense(int n_inputs, int n_neurons,
                   double weight_regularizer_l1 = 0.0, double weight_regularizer_l2 = 0.0,
                   double bias_regularizer_l1 = 0.0, double bias_regularizer_l2 = 0.0)
                   {
            weights = (MatrixWrapper::glorot_uniform(n_inputs, n_neurons));
            biases = (MatrixWrapper(1, n_neurons, 0.0));
            weight_regularizer_l1 = (weight_regularizer_l1);
            weight_regularizer_l2 = (weight_regularizer_l2);
            bias_regularizer_l1 = (bias_regularizer_l1);
            bias_regularizer_l2 = (bias_regularizer_l2);
}
        void forward(MatrixWrapper inputs);
        void backward(MatrixWrapper dvalues);
        // bool isTrainable() const override { return true; }
        MatrixWrapper predictions(const MatrixWrapper& outputs) const override;

        std::unique_ptr<Layer> clone() const override {
                return std::make_unique<layer_dense>(*this);
        }

};

#endif