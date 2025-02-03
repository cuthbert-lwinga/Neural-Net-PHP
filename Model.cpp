#include "Model.h"
#include <iostream>
#include <memory>
#include <stdexcept>
#include <cstdio>
#include <algorithm>

// ====================
// InputLayer Implementation
// ====================

void InputLayer::forward(MatrixWrapper inputs) {
    output = inputs;
}

void InputLayer::backward(MatrixWrapper dvalues) {
    // No operation needed for input layer
}

MatrixWrapper InputLayer::predictions(const MatrixWrapper& outputs) const {
    return outputs;
}

// ====================
// Model Implementation
// ====================

Model::Model() : input_layer(std::make_unique<InputLayer>()) {}

Model::Model(const Model& other) :
    input_layer(std::make_unique<InputLayer>(*other.input_layer)),
    loss(other.loss ? other.loss->clone() : nullptr),
    optimizer(other.optimizer ? other.optimizer->clone() : nullptr),
    accuracy(other.accuracy ? other.accuracy->clone() : nullptr)
{
    // Deep copy layers
    for (const auto& layer : other.layers) {
        layers.push_back(layer->clone());
    }
    
    // Rebuild layer connections and trainable layers
    for (size_t i = 0; i < layers.size(); ++i) {
        if (i == 0) {
            layers[i]->prev = input_layer.get();
        } else {
            layers[i]->prev = layers[i-1].get();
        }
        
        if (i < layers.size() - 1) {
            layers[i]->next = layers[i+1].get();
        }
        
        if (auto* dense = dynamic_cast<layer_dense*>(layers[i].get())) {
            trainable_layers.push_back(layers[i].get());
        }
    }
    
    output_layer_activation = layers.empty() ? nullptr : layers.back().get();
    
    if (other.softmax_classifier_output) {
        softmax_classifier_output = std::make_unique<Activation_Softmax_Loss_CategoricalCrossentropy>(
            *other.softmax_classifier_output);
    }
}

void Model::add(std::unique_ptr<Layer> layer) {
    layers.push_back(std::move(layer));
}

void Model::set(std::unique_ptr<Loss> loss_func, 
               std::unique_ptr<Optimizer> optimizer_func,
               std::unique_ptr<Accuracy> accuracy_func) {
    loss = std::move(loss_func);
    optimizer = std::move(optimizer_func);
    accuracy = std::move(accuracy_func);
}


void Model::finalize() {
    if (layers.empty()) {
        throw std::runtime_error("No layers added to the model");
    }

    trainable_layers.clear();
    const size_t layer_count = layers.size();

    // Connect layers
    for (size_t i = 0; i < layer_count; ++i) {
        if (i == 0) {
            layers[i]->prev = input_layer.get();
        } else {
            layers[i]->prev = layers[i-1].get();
        }

        layers[i]->next = (i < layer_count - 1) ? layers[i+1].get() : nullptr;

        if (auto* dense = dynamic_cast<layer_dense*>(layers[i].get())) {
            trainable_layers.push_back(layers[i].get());
        }
    }

    output_layer_activation = layers.back().get();

    // Handle softmax crossentropy optimization
    if (dynamic_cast<Activation_Softmax*>(output_layer_activation) &&
        dynamic_cast<Loss_CategoricalCrossentropy*>(loss.get())) {
        softmax_classifier_output = 
            std::make_unique<Activation_Softmax_Loss_CategoricalCrossentropy>();
    }

    if (!loss || !optimizer || !accuracy) {
        throw std::runtime_error("Loss, optimizer, and accuracy must be set before finalization");
    }
}

MatrixWrapper Model::forward(const MatrixWrapper& X, bool training) {
    input_layer->forward(X);
    
    for (auto& layer : layers) {
        layer->forward(layer->prev->output);
    }
    
    return layers.back()->output;
}

// void Model::backward(const MatrixWrapper& output, const MatrixWrapper& y) {
//     if (softmax_classifier_output) {
//         softmax_classifier_output->backward(output, y);
//         layers.back()->dinputs = softmax_classifier_output->dinputs;
//     } else {
//         loss->backward(output, y);
//         layers.back()->dinputs = loss->dinputs;
//     }

//     for (auto it = layers.rbegin(); it != layers.rend(); ++it) {
//         (*it)->backward((*it)->dinputs);
//     }
// }

void Model::backward(const MatrixWrapper& output, const MatrixWrapper& y) {
    // std::cout << "Backward pass input shapes - output: [" << output.getRows() << ", " << output.getCols() 
    //           << "], y: [" << y.getRows() << ", " << y.getCols() << "]" << std::endl;
    
    // If softmax classifier
    if (softmax_classifier_output) {
        // std::cout << "Using softmax classifier backward" << std::endl;
        softmax_classifier_output->backward(output, y);
        layers.back()->dinputs = softmax_classifier_output->dinputs;
        
        for (int i = layers.size() - 2; i >= 0; --i) {
            // std::cout << "Layer " << i << " backward - dinputs shape: [" 
            //           << layers[i + 1]->dinputs.getRows() << ", " 
            //           << layers[i + 1]->dinputs.getCols() << "]" << std::endl;
            layers[i]->backward(layers[i + 1]->dinputs);
        }
        return;
    }

    // Regular backward pass
    loss->backward(output, y);
    for (int i = layers.size() - 1; i >= 0; --i) {
        // std::cout << "Layer " << i << " backward - dinputs shape: [" 
        //           << layers[i]->dinputs.getRows() << ", " 
        //           << layers[i]->dinputs.getCols() << "]" << std::endl;
        if (i == layers.size() - 1) {
            layers[i]->backward(layers[i]->next->dinputs);
        } else {
            layers[i]->backward(layers[i + 1]->dinputs);
        }
    }
}

void Model::train(const MatrixWrapper& X, const MatrixWrapper& y, 
                int epochs, int batch_size, int print_every,
                std::pair<MatrixWrapper, MatrixWrapper>* validation_data) {
    
    if (epochs <= 0 || batch_size < -1 || print_every <= 0) {
        throw std::invalid_argument("Invalid training parameters");
    }

    const int num_samples = X.getRows();
    int train_steps = 1;
    
    if (batch_size != -1) {
        train_steps = (num_samples + batch_size - 1) / batch_size; // Ceiling division
    }

    // Training loop
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        std::cout << "Epoch " << epoch << "/" << epochs << std::endl;
        
        loss->new_pass();
        accuracy->new_pass();

        for (int step = 0; step < train_steps; ++step) {
            // Batch selection
            MatrixWrapper batch_X, batch_y;
            if (batch_size == -1) {
                batch_X = X;
                batch_y = y;
            } else {
                const int start = step * batch_size;
                const int end = std::min(start + batch_size, num_samples);
                batch_X = X.slice(start, end - start, 0);
                batch_y = y.slice(start, end - start, 0);
            }

            // Forward pass
            MatrixWrapper output = forward(batch_X, true);
            
            // Calculate loss
            auto [data_loss, reg_loss] = loss->calculate(output, batch_y, true);
            const double total_loss = data_loss + reg_loss;
            
            // Calculate accuracy
            MatrixWrapper predictions = output_layer_activation->predictions(output);
            const double acc = accuracy->calculate(predictions, batch_y);

            // Backward pass
            backward(output, batch_y);

            // Update parameters
            optimizer->pre_update_params();
            for (auto layer : trainable_layers) {
                optimizer->update_params(*dynamic_cast<layer_dense*>(layer));
            }
            optimizer->post_update_params();

            // Progress reporting
            if (step % print_every == 0 || step == train_steps - 1) {
                printf("Step %4d - acc: %.3f, loss: %.3f (data: %.3f, reg: %.3f), lr: %.5f\n",
                      step, acc, total_loss, data_loss, reg_loss, 
                      optimizer->current_learning_rate);
            }
        }

        // Epoch statistics
        auto [epoch_data_loss, epoch_reg_loss] = loss->calculate_accumulated(true);
        const double epoch_loss = epoch_data_loss + epoch_reg_loss;
        const double epoch_acc = accuracy->calculate_accumulated();
        
        printf("Training results - acc: %.3f, loss: %.3f\n", epoch_acc, epoch_loss);

        // Validation
        if (validation_data) {
            evaluate(validation_data->first, validation_data->second, batch_size);
        }
    }
}

MatrixWrapper Model::predict(const MatrixWrapper& X, int batch_size) {
    const int num_samples = X.getRows();
    std::vector<MatrixWrapper> outputs;
    
    if (batch_size == -1) {
        outputs.push_back(forward(X, false));
    } else {
        const int steps = (num_samples + batch_size - 1) / batch_size;
        for (int step = 0; step < steps; ++step) {
            const int start = step * batch_size;
            const int end = std::min(start + batch_size, num_samples);
            outputs.push_back(forward(X.slice(start, end - start, 0), false));
        }
    }
    
    // Concatenate results
    return MatrixWrapper::vstack(outputs);
}

void Model::evaluate(const MatrixWrapper& X_val, const MatrixWrapper& y_val, int batch_size) {
    const int num_samples = X_val.getRows();
    int steps = 1;
    
    if (batch_size != -1) {
        steps = (num_samples + batch_size - 1) / batch_size;
    }

    loss->new_pass();
    accuracy->new_pass();

    for (int step = 0; step < steps; ++step) {
        MatrixWrapper batch_X, batch_y;
        if (batch_size == -1) {
            batch_X = X_val;
            batch_y = y_val;
        } else {
            const int start = step * batch_size;
            const int end = std::min(start + batch_size, num_samples);
            batch_X = X_val.slice(start, end - start, 0);
            batch_y = y_val.slice(start, end - start, 0);
        }

        MatrixWrapper output = forward(batch_X, false);
        loss->calculate(output, batch_y);
        accuracy->calculate(output_layer_activation->predictions(output), batch_y);
    }

    const double val_loss = loss->calculate_accumulated().first;
    const double val_acc = accuracy->calculate_accumulated();
    printf("Validation results - acc: %.3f, loss: %.3f\n", val_acc, val_loss);
}

// ====================
// Parameter Management
// ====================

std::vector<std::pair<MatrixWrapper, MatrixWrapper>> Model::get_parameters() const {
    std::vector<std::pair<MatrixWrapper, MatrixWrapper>> params;
    for (auto layer : trainable_layers) {
        if (auto* dense = dynamic_cast<layer_dense*>(layer)) {
            params.emplace_back(dense->weights, dense->biases);
        }
    }
    return params;
}

void Model::set_parameters(const std::vector<std::pair<MatrixWrapper, MatrixWrapper>>& parameters) {
    if (parameters.size() != trainable_layers.size()) {
        throw std::runtime_error("Parameter count mismatch");
    }
    
    for (size_t i = 0; i < trainable_layers.size(); ++i) {
        if (auto* dense = dynamic_cast<layer_dense*>(trainable_layers[i])) {
            dense->weights = parameters[i].first;
            dense->biases = parameters[i].second;
        }
    }
}

// ====================
// Serialization
// ====================

void Model::save_parameters(const std::string& path) const {
    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open file: " + path);

    const auto params = get_parameters();
    const size_t num_layers = params.size();
    file.write(reinterpret_cast<const char*>(&num_layers), sizeof(num_layers));

    for (const auto& [weights, biases] : params) {
        // Save weights
        size_t rows = weights.getRows(), cols = weights.getCols();
        file.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
        file.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
        file.write(reinterpret_cast<const char*>(weights.data.data()), rows * cols * sizeof(double));

        // Save biases
        rows = biases.getRows(), cols = biases.getCols();
        file.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
        file.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
        file.write(reinterpret_cast<const char*>(biases.data.data()), rows * cols * sizeof(double));
    }
}

void Model::load_parameters(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open file: " + path);

    size_t num_layers;
    file.read(reinterpret_cast<char*>(&num_layers), sizeof(num_layers));

    std::vector<std::pair<MatrixWrapper, MatrixWrapper>> params;
    for (size_t i = 0; i < num_layers; ++i) {
        // Load weights
        size_t rows, cols;
        file.read(reinterpret_cast<char*>(&rows), sizeof(rows));
        file.read(reinterpret_cast<char*>(&cols), sizeof(cols));
        MatrixWrapper weights(rows, cols);
        file.read(reinterpret_cast<char*>(weights.data.data()), rows * cols * sizeof(double));

        // Load biases
        file.read(reinterpret_cast<char*>(&rows), sizeof(rows));
        file.read(reinterpret_cast<char*>(&cols), sizeof(cols));
        MatrixWrapper biases(rows, cols);
        file.read(reinterpret_cast<char*>(biases.data.data()), rows * cols * sizeof(double));

        params.emplace_back(weights, biases);
    }

    set_parameters(params);
}

void Model::save(const std::string& path) const {
    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open file: " + path);

    // Save layer types and configurations
    const size_t num_layers = layers.size();
    file.write(reinterpret_cast<const char*>(&num_layers), sizeof(num_layers));

    for (const auto& layer : layers) {
        LayerType type = LayerType::Dense;
        if (dynamic_cast<Activation_ReLU*>(layer.get())) {
            type = LayerType::ReLU;
        } else if (dynamic_cast<Activation_Softmax*>(layer.get())) {
            type = LayerType::Softmax;
        }
        file.write(reinterpret_cast<const char*>(&type), sizeof(type));

        if (auto* dense = dynamic_cast<layer_dense*>(layer.get())) {
            file.write(reinterpret_cast<const char*>(&dense->weight_regularizer_l1), sizeof(double));
            file.write(reinterpret_cast<const char*>(&dense->weight_regularizer_l2), sizeof(double));
            file.write(reinterpret_cast<const char*>(&dense->bias_regularizer_l1), sizeof(double));
            file.write(reinterpret_cast<const char*>(&dense->bias_regularizer_l2), sizeof(double));
        }
    }

    // Save parameters to separate file
    save_parameters(path + ".params");
}

std::unique_ptr<Model> Model::load(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open file: " + path);

    auto model = std::make_unique<Model>();
    
    // Load layer structure
    size_t num_layers;
    file.read(reinterpret_cast<char*>(&num_layers), sizeof(num_layers));

    for (size_t i = 0; i < num_layers; ++i) {
        LayerType type;
        file.read(reinterpret_cast<char*>(&type), sizeof(type));

        switch (type) {
            case LayerType::Dense: {
                double l1w, l2w, l1b, l2b;
                file.read(reinterpret_cast<char*>(&l1w), sizeof(double));
                file.read(reinterpret_cast<char*>(&l2w), sizeof(double));
                file.read(reinterpret_cast<char*>(&l1b), sizeof(double));
                file.read(reinterpret_cast<char*>(&l2b), sizeof(double));
                
                auto layer = std::make_unique<layer_dense>(0, 0, l1w, l2w, l1b, l2b);
                model->add(std::move(layer));
                break;
            }
            case LayerType::ReLU:
                model->add(std::make_unique<Activation_ReLU>());
                break;
            case LayerType::Softmax:
                model->add(std::make_unique<Activation_Softmax>());
                break;
            default:
                throw std::runtime_error("Invalid layer type in file");
        }
    }

    // Load parameters and finalize
    model->load_parameters(path + ".params");
    model->finalize();
    return model;
}