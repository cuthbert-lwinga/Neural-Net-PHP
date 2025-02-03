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
// #include "gnuplot-iostream.h"
#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <memory>

using namespace std;

int main() {
    try {
        // Create larger dataset
        auto [X_data, y_data] = utility::spiral_data(12000, 3);  // More training samples
        auto [X_test_data, y_test_data] = utility::spiral_data(2000, 3);  // More test samples
        
        // Create matrices
        MatrixWrapper X(X_data);
        MatrixWrapper X_test(X_test_data);

        // One-hot encoding
        std::vector<std::vector<double>> y_one_hot(y_data.size(), std::vector<double>(3, 0.0));
        std::vector<std::vector<double>> y_test_one_hot(y_test_data.size(), std::vector<double>(3, 0.0));
        
        for(size_t i = 0; i < y_data.size(); ++i) {
            y_one_hot[i][static_cast<int>(y_data[i])] = 1.0;
        }
        for(size_t i = 0; i < y_test_data.size(); ++i) {
            y_test_one_hot[i][static_cast<int>(y_test_data[i])] = 1.0;
        }
        
        MatrixWrapper y(y_one_hot);
        MatrixWrapper y_test(y_test_one_hot);

        // Create model
        Model model;
        
        // Deeper architecture
        model.add(std::make_unique<layer_dense>(2, 128, 0.0, 5e-4));
        model.add(std::make_unique<Activation_ReLU>());
        model.add(std::make_unique<Layer_Dropout>(0.2));

        model.add(std::make_unique<layer_dense>(128, 64));
        model.add(std::make_unique<Activation_ReLU>());
        model.add(std::make_unique<Layer_Dropout>(0.2));

        model.add(std::make_unique<layer_dense>(64, 32));
        model.add(std::make_unique<Activation_ReLU>());
        model.add(std::make_unique<Layer_Dropout>(0.1));

        model.add(std::make_unique<layer_dense>(32, 3));
        model.add(std::make_unique<Activation_Softmax>());
        
        // Create objects with optimized parameters
        auto loss = std::make_unique<Loss_CategoricalCrossentropy>();
        auto optimizer = std::make_unique<Optimizer_Adam>(0.001, 5e-4);  // Lower learning rate
        auto accuracy = std::make_unique<Accuracy_Categorical>();

        model.set(std::move(loss), std::move(optimizer), std::move(accuracy));
        model.finalize();
        
        auto validation_data = std::make_pair(X_test, y_test);
        
        // Train with smaller batch size
        model.train(X, y, 
                   2000,    // More epochs
                   32,     // Smaller batch size
                   100, 
                   &validation_data);
        
        model.save("spiral_model_optimized.bin");
        
    } catch (const std::exception& e) {
        std::cerr << "Error occurred: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}