#ifndef OPTIMIZER_ADAGRAD_CPP
#define OPTIMIZER_ADAGRAD_CPP

#include "layer_dense.h"
#include "matrixwrapper.h"

class Optimizer_Adagrad {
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
       layer.weight_cache = layer.weight_cache + layer.dweights.pow(2.0);
       layer.bias_cache = layer.bias_cache + layer.dbiases.pow(2.0);

       // Vanilla SGD parameter update + normalization with square rooted cache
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