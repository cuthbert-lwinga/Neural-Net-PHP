#ifndef OPTIMIZER_ADAM_CPP
#define OPTIMIZER_ADAM_CPP

#include "layer_dense.h"
#include "matrixwrapper.h"

class Optimizer_Adam {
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

   void pre_update_params() {
       if (decay != 0.0) {
           current_learning_rate = learning_rate * (1.0 / (1.0 + decay * iterations));
       }
   }

   void update_params(layer_dense& layer) {
       // Initialize momentum and cache arrays if they don't exist
       if (!layer.has_cache) {
           layer.weight_momentums = MatrixWrapper::zeros_like(layer.weights);
           layer.weight_cache = MatrixWrapper::zeros_like(layer.weights);
           layer.bias_momentums = MatrixWrapper::zeros_like(layer.biases);
           layer.bias_cache = MatrixWrapper::zeros_like(layer.biases);
           layer.has_cache = true;
       }

       // Update momentum with current gradients
       layer.weight_momentums = (layer.weight_momentums * beta_1) + 
                              (layer.dweights * (1.0 - beta_1));
       layer.bias_momentums = (layer.bias_momentums * beta_1) + 
                            (layer.dbiases * (1.0 - beta_1));

       // Get corrected momentum 
       MatrixWrapper weight_momentums_corrected = layer.weight_momentums / 
           (1.0 - std::pow(beta_1, iterations + 1));
       MatrixWrapper bias_momentums_corrected = layer.bias_momentums / 
           (1.0 - std::pow(beta_1, iterations + 1));

       // Update cache with squared current gradients
       layer.weight_cache = (layer.weight_cache * beta_2) + 
                          (layer.dweights.pow(2.0) * (1.0 - beta_2));
       layer.bias_cache = (layer.bias_cache * beta_2) + 
                        (layer.dbiases.pow(2.0) * (1.0 - beta_2));

       // Get corrected cache
       MatrixWrapper weight_cache_corrected = layer.weight_cache /
           (1.0 - std::pow(beta_2, iterations + 1));
       MatrixWrapper bias_cache_corrected = layer.bias_cache /
           (1.0 - std::pow(beta_2, iterations + 1));

       // Vanilla SGD parameter update + normalization with square rooted cache
       layer.weights = layer.weights + 
           (weight_momentums_corrected * (-current_learning_rate) /
           (weight_cache_corrected.sqrt().addScalar(epsilon)));

       layer.biases = layer.biases + 
           (bias_momentums_corrected * (-current_learning_rate) /
           (bias_cache_corrected.sqrt().addScalar(epsilon)));
   }

   void post_update_params() {
       iterations++;
   }
};

#endif