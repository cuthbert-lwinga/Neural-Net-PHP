#ifndef OPTIMIZER_ADAGRAD_H
#define OPTIMIZER_ADAGRAD_H

#include "layer_dense.h"
#include "matrixwrapper.h"
#include "Optimizer.h"

class Optimizer_Adagrad : public Optimizer {
private:
public:
   double learning_rate;
   double current_learning_rate;
   double decay;
   double epsilon;
   int iterations;
   // Constructor with default values
   Optimizer_Adagrad(double learning_rate = 1.0, double decay = 0.0, double epsilon = 1e-7)
       : learning_rate(learning_rate),
         current_learning_rate(learning_rate), 
         decay(decay),
         epsilon(epsilon),
         iterations(0) {}

   void pre_update_params();
   
   void update_params(layer_dense& layer);

   void post_update_params();

      std::unique_ptr<Optimizer> clone() const override {
      return std::make_unique<Optimizer_Adagrad>(*this);
   }
};

#endif