#ifndef OPTIMIZER_ADAM_H
#define OPTIMIZER_ADAM_H

#include "layer_dense.h"
#include "matrixwrapper.h"
#include "Optimizer.cpp"

class Optimizer_Adam : public Optimizer{
public:
   double learning_rate;
   double current_learning_rate;
   double decay;
   double epsilon;
   double beta_1;
   double beta_2;
   int iterations;

   // Constructor with default values
   Optimizer_Adam(double learning_rate = 0.001, double decay = 0.0,
                 double epsilon = 1e-7, double beta_1 = 0.9, double beta_2 = 0.999)
       : learning_rate(learning_rate),
         current_learning_rate(learning_rate),
         decay(decay),
         epsilon(epsilon),
         beta_1(beta_1),
         beta_2(beta_2),
         iterations(0) {}

   void pre_update_params();

   void update_params(layer_dense& layer);

   void post_update_params() ;

      std::unique_ptr<Optimizer> clone() const override {
      return std::make_unique<Optimizer_Adam>(*this);
   }
};

#endif