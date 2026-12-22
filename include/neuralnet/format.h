// .nnp container: a JSON header plus named float32 tensors. Used for model files and for
// test-vector files. Written the same way by C++ and by python/nnp_format.py.
// Byte layout is described in docs/FORMAT.md.
#pragma once

#include "neuralnet/json.h"
#include "neuralnet/tensor.h"

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace nn {

constexpr uint32_t kFormatVersion = 1;

struct TensorFile {
    json::Value header;                    // everything except the "tensors" table
    std::map<std::string, Tensor> tensors;

    const Tensor& tensor(const std::string& name) const;   // throws if missing
};

// Writes atomically (temporary file, then rename). The header must not contain the reserved
// keys "tensors", "blob_size" or "blob_crc32"; they are filled in here.
void write_tensor_file(const std::string& path, const json::Value& header,
                       const std::vector<std::pair<std::string, const Tensor*>>& tensors);

// Checks the magic, version, sizes, offsets and checksum before trusting anything, so a
// damaged or hostile file gives a clear error instead of a crash.
TensorFile read_tensor_file(const std::string& path);

uint32_t crc32(const void* data, size_t size, uint32_t crc = 0);   // same as zlib.crc32

}  // namespace nn
