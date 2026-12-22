// One seedable random source, so a run can be repeated exactly.
#pragma once

#include <cstdint>
#include <random>

namespace glnn {

void set_seed(uint64_t seed);
std::mt19937_64& rng();   // process-wide generator (not thread-safe; used on the main thread)

}  // namespace glnn
