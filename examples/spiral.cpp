// The original demo, rewritten: classify 3 interleaved spirals, then save and reload the model.
//   build/release/spiral [epochs]
#include "neuralnet/neuralnet.h"

#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    using namespace nn;
    const int epochs = argc > 1 ? std::atoi(argv[1]) : 30;
    set_seed(42);

    auto [X, y] = data::spiral(12000, 3);
    auto [X_test, y_test] = data::spiral(3000, 3);

    Model model;
    model.add<Dense>(2, 128, DenseRegularization{0.0, 5e-4, 0.0, 5e-4});
    model.add<ReLU>();
    model.add<Dropout>(0.1f);
    model.add<Dense>(128, 64);
    model.add<ReLU>();
    model.add<Dense>(64, 3);
    model.add<Softmax>();
    model.set_input_shape({-1, 2});
    model.set(std::make_unique<CategoricalCrossentropy>(), std::make_unique<Adam>(0.005, 1e-4),
              std::make_unique<CategoricalAccuracy>());
    std::printf("%s\n", model.summary().c_str());

    TrainOptions opts;
    opts.epochs = epochs;
    opts.batch_size = 128;
    opts.val_x = &X_test;
    opts.val_y = &y_test;
    model.train(X, y, opts);

    model.metadata["dataset"] = "spiral 3 classes";
    model.save("spiral.nnp");

    Model loaded = Model::load("spiral.nnp");
    loaded.set(std::make_unique<CategoricalCrossentropy>(), nullptr, std::make_unique<CategoricalAccuracy>());
    Metrics m = loaded.evaluate(X_test, y_test);
    std::printf("reloaded spiral.nnp: test accuracy %.3f, loss %.4f\n", m.accuracy, m.data_loss);
    return 0;
}
