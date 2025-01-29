#ifndef OPTIMIZER_RMSPROP_CPP
#define OPTIMIZER_RMSPROP_CPP

#include "layer_dense.h"
#include "matrixwrapper.h"

class Optimizer_RMSprop {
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

   void pre_update_params() {
       if (decay != 0.0) {
           current_learning_rate = learning_rate * (1.0 / (1.0 + decay * iterations));
       }
   }

   void update_params(layer_dense& layer) {
       // Initialize cache arrays if they don't exist
       if (!layer.has_cache) {
           layer.weight_cache = MatrixWrapper::zeros_like(layer.weights);
           layer.bias_cache = MatrixWrapper::zeros_like(layer.biases);
           layer.has_cache = true;
       }

       // Update cache with squared current gradients
       layer.weight_cache = (layer.weight_cache * rho) + 
                          (layer.dweights.pow(2.0) * (1.0 - rho));
       
       layer.bias_cache = (layer.bias_cache * rho) + 
                        (layer.dbiases.pow(2.0) * (1.0 - rho));

       // Parameter update with square rooted cache
       layer.weights = layer.weights + 
                      (layer.dweights * (-current_learning_rate) / 
                      (layer.weight_cache.sqrt().addScalar(epsilon)));

       layer.biases = layer.biases + 
                     (layer.dbiases * (-current_learning_rate) / 
                     (layer.bias_cache.sqrt().addScalar(epsilon)));
   }

   void post_update_params() {
       iterations++;
   }
};

#endif