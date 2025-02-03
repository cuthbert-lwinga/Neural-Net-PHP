#ifndef MODEL_H
#define MODEL_H

#include "matrixwrapper.h"
#include "layer_dense.h"
#include "Optimizer.h"
#include "Accuracy.h"
#include "Layer.h"
#include "Loss.h"
#include "Activation_ReLU.h"
#include "Activation_Softmax.h"
#include "Loss_CategoricalCrossentropy.h"
#include "Activation_Softmax_Loss_CategoricalCrossentropy.h"
#include "Loss.h"
#include <vector>
#include <memory>
#include <iostream>
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <fstream>  
#include <string>
#include <utility>


class InputLayer : public Layer {
public:
    void forward(MatrixWrapper inputs) override;
    void backward(MatrixWrapper dvalues) override;
    MatrixWrapper predictions(const MatrixWrapper& outputs) const override;
    std::unique_ptr<Layer> clone() const override {
        return std::unique_ptr<Layer>(new InputLayer(*this));
    }

};

class Model {
private:
    std::vector<std::unique_ptr<Layer>> layers;
    std::vector<Layer*> trainable_layers;
    std::unique_ptr<Loss> loss;
    std::unique_ptr<Optimizer> optimizer;
    std::unique_ptr<Accuracy> accuracy;
    std::unique_ptr<InputLayer> input_layer;
    Layer* output_layer_activation = nullptr;
    std::unique_ptr<Activation_Softmax_Loss_CategoricalCrossentropy> softmax_classifier_output;

    enum class LayerType { Dense, ReLU, Softmax };

public:
    Model();
    Model(const Model& other);
    Model& operator=(const Model& other) = delete;

    // Core interface
    void add(std::unique_ptr<Layer> layer);
    void set(std::unique_ptr<Loss> loss_func,
             std::unique_ptr<Optimizer> optimizer_func,
             std::unique_ptr<Accuracy> accuracy_func);
    void finalize();

    // Training functionality
    void train(const MatrixWrapper& X, const MatrixWrapper& y,
               int epochs = 1, int batch_size = -1, int print_every = 1,
               std::pair<MatrixWrapper, MatrixWrapper>* validation_data = nullptr);

    // Prediction/evaluation
    MatrixWrapper predict(const MatrixWrapper& X, int batch_size = -1);
    void evaluate(const MatrixWrapper& X_val, const MatrixWrapper& y_val, int batch_size = -1);

    // Serialization
    void save(const std::string& path) const;
    static std::unique_ptr<Model> load(const std::string& path);
    void save_parameters(const std::string& path) const;
    void load_parameters(const std::string& path);

private:
    // Internal methods
    MatrixWrapper forward(const MatrixWrapper& X, bool training);
    void backward(const MatrixWrapper& output, const MatrixWrapper& y);
    std::vector<std::pair<MatrixWrapper, MatrixWrapper>> get_parameters() const;
    void set_parameters(const std::vector<std::pair<MatrixWrapper, MatrixWrapper>>& params);
    void clean_temporary_data() const;
};


#endif