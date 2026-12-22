#include "neuralnet/random.h"

namespace nn {

namespace {
std::mt19937_64& generator() {
    static std::mt19937_64 gen(std::random_device{}());
    return gen;
}
}  // namespace

void set_seed(uint64_t seed) { generator().seed(seed); }
std::mt19937_64& rng() { return generator(); }

}  // namespace nn
