#include "neuralnet/optimizer.h"

#include <cmath>
#include <stdexcept>

namespace nn {

void Optimizer::pre_update() {
    if (decay != 0.0) current_learning_rate = learning_rate / (1.0 + decay * static_cast<double>(iterations));
}

Optimizer::Slot& Optimizer::slot(const Param& p) {
    auto it = slots_.find(p.value);
    if (it == slots_.end() || it->second.a.size() != p.value->size()) {
        Slot s{Tensor(p.value->shape()), Tensor(p.value->shape())};
        it = slots_.insert_or_assign(p.value, std::move(s)).first;
    }
    return it->second;
}

namespace {
void check(const Param& p) {
    if (!p.value || !p.grad || p.value->size() != p.grad->size())
        throw std::logic_error("optimizer: parameter \"" + p.name + "\" has no matching gradient");
}
}  // namespace

void SGD::update(const Param& p) {
    check(p);
    const float lr = static_cast<float>(current_learning_rate);
    if (momentum != 0.0) {
        Slot& s = slot(p);  // a = velocity
        s.a.arr() = static_cast<float>(momentum) * s.a.arr() - lr * p.grad->arr();
        p.value->arr() += s.a.arr();
    } else {
        p.value->arr() -= lr * p.grad->arr();
    }
}

void Adagrad::update(const Param& p) {
    check(p);
    Slot& s = slot(p);  // a = sum of squared gradients
    s.a.arr() += p.grad->arr().square();
    p.value->arr() -= static_cast<float>(current_learning_rate) * p.grad->arr() /
                      (s.a.arr().sqrt() + static_cast<float>(epsilon));
}

void RMSprop::update(const Param& p) {
    check(p);
    Slot& s = slot(p);  // a = moving average of squared gradients
    const float r = static_cast<float>(rho);
    s.a.arr() = r * s.a.arr() + (1.0f - r) * p.grad->arr().square();
    p.value->arr() -= static_cast<float>(current_learning_rate) * p.grad->arr() /
                      (s.a.arr().sqrt() + static_cast<float>(epsilon));
}

void Adam::update(const Param& p) {
    check(p);
    Slot& s = slot(p);  // a = momentum, b = cache
    if (weight_decay > 0.0) p.value->arr() *= static_cast<float>(1.0 - current_learning_rate * weight_decay);
    const float b1 = static_cast<float>(beta_1), b2 = static_cast<float>(beta_2);
    s.a.arr() = b1 * s.a.arr() + (1.0f - b1) * p.grad->arr();
    s.b.arr() = b2 * s.b.arr() + (1.0f - b2) * p.grad->arr().square();
    const double t = static_cast<double>(iterations + 1);
    const float m_corr = static_cast<float>(1.0 / (1.0 - std::pow(beta_1, t)));
    const float v_corr = static_cast<float>(1.0 / (1.0 - std::pow(beta_2, t)));
    p.value->arr() -= static_cast<float>(current_learning_rate) * (s.a.arr() * m_corr) /
                      ((s.b.arr() * v_corr).sqrt() + static_cast<float>(epsilon));
}

}  // namespace nn
