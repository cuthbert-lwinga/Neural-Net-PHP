#ifndef OPTIMIZER_H
#define OPTIMIZER_H
#include <memory> 

class layer_dense;

class Optimizer {
public:
    double current_learning_rate;

    virtual ~Optimizer() = default;

    // Pure virtual functions that derived classes must implement
    virtual void pre_update_params() = 0;
    virtual void update_params(layer_dense& layer) = 0;
    virtual void post_update_params() = 0;
    virtual std::unique_ptr<Optimizer> clone() const = 0;
};

#endif