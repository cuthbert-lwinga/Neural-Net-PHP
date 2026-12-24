// Optimizers update parameters from their gradients after each batch.
// Per-parameter state (momentum, caches) is kept here, not in the layers.
#pragma once

#include "neuralnet/layer.h"

#include <string>
#include <unordered_map>

namespace nn {

class Optimizer {
public:
    Optimizer(double lr, double decay_rate) : learning_rate(lr), current_learning_rate(lr), decay(decay_rate) {}
    virtual ~Optimizer() = default;
    virtual std::string type() const = 0;

    void pre_update();                       // apply learning-rate decay for this step
    virtual void update(const Param& p) = 0;
    void post_update() { ++iterations; }
    void reset() { slots_.clear(); iterations = 0; current_learning_rate = learning_rate; }

    double learning_rate;
    double current_learning_rate;
    double decay;
    int64_t iterations = 0;

protected:
    struct Slot { Tensor a, b; };
    Slot& slot(const Param& p);              // zero-initialised on first use

private:
    std::unordered_map<const Tensor*, Slot> slots_;
};

class SGD : public Optimizer {
public:
    explicit SGD(double lr = 1.0, double decay_rate = 0.0, double momentum_factor = 0.0)
        : Optimizer(lr, decay_rate), momentum(momentum_factor) {}
    std::string type() const override { return "sgd"; }
    void update(const Param& p) override;
    double momentum;
};

class Adagrad : public Optimizer {
public:
    explicit Adagrad(double lr = 1.0, double decay_rate = 0.0, double eps = 1e-7)
        : Optimizer(lr, decay_rate), epsilon(eps) {}
    std::string type() const override { return "adagrad"; }
    void update(const Param& p) override;
    double epsilon;
};

class RMSprop : public Optimizer {
public:
    explicit RMSprop(double lr = 0.001, double decay_rate = 0.0, double eps = 1e-7, double rho_value = 0.9)
        : Optimizer(lr, decay_rate), epsilon(eps), rho(rho_value) {}
    std::string type() const override { return "rmsprop"; }
    void update(const Param& p) override;
    double epsilon, rho;
};

// weight_decay > 0 makes it AdamW: weights shrink by lr * weight_decay each step, apart from the
// gradient (decoupled, like torch.optim.AdamW).
class Adam : public Optimizer {
public:
    explicit Adam(double lr = 0.001, double decay_rate = 0.0, double eps = 1e-7, double b1 = 0.9, double b2 = 0.999,
                  double weight_decay_value = 0.0)
        : Optimizer(lr, decay_rate), epsilon(eps), beta_1(b1), beta_2(b2), weight_decay(weight_decay_value) {}
    std::string type() const override { return weight_decay > 0.0 ? "adamw" : "adam"; }
    void update(const Param& p) override;
    double epsilon, beta_1, beta_2, weight_decay;
};

}  // namespace nn
