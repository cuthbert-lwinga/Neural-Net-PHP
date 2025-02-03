#ifndef OPTIMIZER_RMSPROP_H
#define OPTIMIZER_RMSPROP_H

#include "layer_dense.h"
#include "matrixwrapper.h"
#include "Optimizer.cpp"

class Optimizer_RMSprop : public Optimizer{
public:
   double learning_rate;
   double current_learning_rate;  
   double decay;
   double epsilon;
   double rho;
   int iterations;
   // Constructor with default values
   Optimizer_RMSprop(double learning_rate = 0.001, double decay = 0.0, 
                    double epsilon = 1e-7, double rho = 0.9)
       : learning_rate(learning_rate),
         current_learning_rate(learning_rate),
         decay(decay),
         epsilon(epsilon),
         rho(rho),
         iterations(0) {}

   void pre_update_params() ;

   void update_params(layer_dense& layer) ;

   void post_update_params();

   std::unique_ptr<Optimizer> clone() const override {
      return std::make_unique<Optimizer_RMSprop>(*this);
   }

};

#endif