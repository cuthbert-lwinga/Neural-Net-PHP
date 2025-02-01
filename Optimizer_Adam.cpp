#include "Optimizer_Adam.h"

   void Optimizer_Adam::pre_update_params() {
       if (decay != 0.0) {
           current_learning_rate = learning_rate * (1.0 / (1.0 + decay * iterations));
       }
   }

   void Optimizer_Adam::update_params(layer_dense& layer) {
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

   void Optimizer_Adam::post_update_params() {
       iterations++;
   }
