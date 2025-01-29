#include "matrixwrapper.h"
#include "layer_dense.h"
#include "utility.cpp"
#include "Activation_ReLU.cpp"
#include "Activation_Softmax.cpp"
#include "Loss_CategoricalCrossentropy.cpp"
#include "Activation_Softmax_Loss_CategoricalCrossentropy.cpp"
#include "Optimizer_SGD.cpp"
#include "Optimizer_Adagrad.cpp";
#include "Optimizer_RMSprop.cpp";
#include "Optimizer_Adam.cpp";
#include "Layer_Dropout.cpp";
#include <iostream>

using namespace std;

int main() {
   // Create dataset
   auto [X_vec, y_vec] = utility::spiral_data(1000, 3);  // Increased to 1000 samples
   MatrixWrapper X(X_vec);
   vector<vector<double>> y_2d;
   for(const auto& val : y_vec) {
       y_2d.push_back({val});
   }
   MatrixWrapper y(y_2d);

   // Create Dense layers with regularization
   layer_dense dense1(2, 64, 0.0, 5e-4, 0.0, 5e-4);  // L2 regularization
   Activation_ReLU activation1;
   Layer_Dropout dropout1(0.1);  // Add dropout layer with 0.1 rate
   layer_dense dense2(64, 3);  // No regularization
   Activation_Softmax_Loss_CategoricalCrossentropy loss_activation;
   
   // Create optimizer
   Optimizer_Adam optimizer(0.05, 5e-5);  // Updated learning rate and decay

   for(int epoch = 0; epoch < 10001; epoch++) {
       // Forward passes
       dense1.foward(X);
       activation1.forward(dense1.output);
       dropout1.forward(activation1.output);  // Add dropout forward pass
       dense2.foward(dropout1.output);  // Use dropout output
       
       // Calculate losses
       double data_loss = loss_activation.forward(dense2.output, y);
       double regularization_loss = 
           loss_activation.calculate_regularization_loss(dense1) + 
           loss_activation.calculate_regularization_loss(dense2);
       double loss = data_loss + regularization_loss;

       // Calculate accuracy
       MatrixWrapper predictions(loss_activation.output.argmax(1));
       MatrixWrapper y_argmax;
       if(y.getCols() > 1) {
           y_argmax = MatrixWrapper(y.argmax(1));
       } else {
           y_argmax = y;
       }
       double accuracy = (predictions.equals(y_argmax)).mean(-1).getItem(0, 0);

       // Print progress
       if(epoch % 100 == 0) {
           cout << "epoch: " << epoch << ", " 
                << "acc: " << accuracy << ", "
                << "loss: " << loss << " ("
                << "data_loss: " << data_loss << ", "
                << "reg_loss: " << regularization_loss << "), "
                << "lr: " << optimizer.current_learning_rate << endl;
       }

       // Backward pass
       loss_activation.backward(loss_activation.output, y);
       dense2.backward(loss_activation.dinputs);
       dropout1.backward(dense2.dinputs);  // Add dropout backward pass
       activation1.backward(dropout1.dinputs);  // Use dropout gradients
       dense1.backward(activation1.dinputs);

       // Update parameters
       optimizer.pre_update_params();
       optimizer.update_params(dense1);
       optimizer.update_params(dense2);
       optimizer.post_update_params();
   }

   return 0;
}