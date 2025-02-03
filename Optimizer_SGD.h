#ifndef OPTIMIZER_SGD_CPP
#define OPTIMIZER_SGD_CPP

#include "layer_dense.h"
#include "matrixwrapper.h"
#include "Optimizer.cpp"

class Optimizer_SGD : public Optimizer{
private:
    double learning_rate;
    double current_learning_rate;
    double decay;
    double momentum;
    int iterations;

public:
    // Constructor with default values
    Optimizer_SGD(double learning_rate = 1.0, double decay = 0.0, double momentum = 0.0)
        : learning_rate(learning_rate), 
          current_learning_rate(learning_rate),
          decay(decay),
          momentum(momentum),
          iterations(0) {}

    void pre_update_params();

    void update_params(layer_dense& layer);

    void post_update_params() ;

    std::unique_ptr<Optimizer> clone() const override {
      return std::make_unique<Optimizer_SGD>(*this);
    }
};

#endif