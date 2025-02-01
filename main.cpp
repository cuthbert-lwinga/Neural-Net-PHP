#include "matrixwrapper.h"
#include "layer_dense.h"
#include "utility.h"
#include "Activation_ReLU.h"
#include "Activation_Softmax.h"
#include "Loss_CategoricalCrossentropy.h"
#include "Activation_Softmax_Loss_CategoricalCrossentropy.h"
#include "Optimizer.h"
#include "Optimizer_SGD.h"
#include "Optimizer_Adagrad.h"
#include "Optimizer_RMSprop.h"
#include "Optimizer_Adam.h"
#include "Layer.h"
#include "Layer_Dropout.h"
#include "Activation_Sigmoid.h"
#include "Loss_BinaryCrossentropy.h"
#include "Activation_Linear.h"
#include "Loss_MeanSquaredError.h"
#include "Loss_MeanAbsoluteError.h"
#include "Model.h"
#include "Accuracy.h"
#include "Accuracy_Categorical.h"
#include "gnuplot-iostream.h"
#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <memory>

int main() {

    try {
        // Create datasets using utility
        auto [X_data, y_data] = utility::spiral_data(100000, 3);  // 300 samples, 3 classes
        auto [X_test_data, y_test_data] = utility::spiral_data(100, 3);  // 60 test samples, 3 classes
        
        // Create X matrices (these are already vector<vector<double>>)
        MatrixWrapper X(X_data);
        MatrixWrapper X_test(X_test_data);

        // Create one-hot encoded y matrices
        std::vector<std::vector<double>> y_one_hot(y_data.size(), std::vector<double>(3, 0.0));
        std::vector<std::vector<double>> y_test_one_hot(y_test_data.size(), std::vector<double>(3, 0.0));
        
        // Convert labels to one-hot encoding
        for(size_t i = 0; i < y_data.size(); ++i) {
            y_one_hot[i][static_cast<int>(y_data[i])] = 1.0;
        }
        for(size_t i = 0; i < y_test_data.size(); ++i) {
            y_test_one_hot[i][static_cast<int>(y_test_data[i])] = 1.0;
        }
        
        MatrixWrapper y(y_one_hot);
        MatrixWrapper y_test(y_test_one_hot);

        // Create the model
        Model model;
        
        // Add layers
        model.add(std::make_unique<layer_dense>(2, 512, 0.0, 5e-4, 0.0, 5e-4));
        model.add(std::make_unique<Activation_ReLU>());
        model.add(std::make_unique<Layer_Dropout>(0.1));
        model.add(std::make_unique<layer_dense>(512, 3));
        model.add(std::make_unique<Activation_Softmax>());
        
        // Create loss, optimizer and accuracy objects
        auto* loss = new Loss_CategoricalCrossentropy();
        auto* optimizer = new Optimizer_Adam(0.05);
        optimizer->decay = 5e-5;
        auto* accuracy = new Accuracy_Categorical();
        
        // Set up the model
        model.set(loss, optimizer, accuracy);
        
        // Finalize the model
        model.finalize();
        
        // Create validation data pair
        auto validation_data = std::make_pair(X_test, y_test);
        
        // Train the model
        model.train(X, y, 10000,100, 100, &validation_data);
        
        // Clean up
        delete loss;
        delete optimizer;
        delete accuracy;
        
    } catch (const std::exception& e) {
        std::cerr << "Error occurred: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
