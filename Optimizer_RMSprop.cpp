#include "Optimizer_RMSprop.h"

   void Optimizer_RMSprop::pre_update_params() {
       if (decay != 0.0) {
           current_learning_rate = learning_rate * (1.0 / (1.0 + decay * iterations));
       }
   }

   void Optimizer_RMSprop::update_params(layer_dense& layer) {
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

   void Optimizer_RMSprop::post_update_params() {
       iterations++;
   }
