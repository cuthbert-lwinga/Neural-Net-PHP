#include "neuralnet/tensor.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace nn {

int64_t shape_size(const Shape& shape) {
    if (shape.empty()) return 0;
    int64_t n = 1;
    for (int64_t d : shape) {
        if (d < 0) throw std::invalid_argument("tensor: negative dimension in " + shape_str(shape));
        if (d != 0 && n > INT64_MAX / d) throw std::invalid_argument("tensor: shape too large");
        n *= d;
    }
    return n;
}

std::string shape_str(const Shape& shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) s += ", ";
        s += shape[i] < 0 ? "?" : std::to_string(shape[i]);
    }
    return s + "]";
}

Tensor::Tensor(Shape shape, float fill) : shape_(std::move(shape)) {
    data_.assign(static_cast<size_t>(shape_size(shape_)), fill);
}

Tensor::Tensor(Shape shape, std::vector<float> values) : shape_(std::move(shape)), data_(values.begin(), values.end()) {
    if (static_cast<int64_t>(data_.size()) != shape_size(shape_))
        throw std::invalid_argument("tensor: " + std::to_string(data_.size()) + " values do not fit shape " + shape_str(shape_));
}

int64_t Tensor::dim(int i) const {
    int n = ndim();
    if (i < 0) i += n;
    if (i < 0 || i >= n) throw std::out_of_range("tensor: dim " + std::to_string(i) + " of " + shape_str(shape_));
    return shape_[static_cast<size_t>(i)];
}

void Tensor::resize(const Shape& shape) {
    shape_ = shape;
    data_.resize(static_cast<size_t>(shape_size(shape_)));
}

void Tensor::reshape(const Shape& shape) {
    if (shape_size(shape) != size())
        throw std::invalid_argument("tensor: cannot reshape " + shape_str(shape_) + " to " + shape_str(shape));
    shape_ = shape;
}

Tensor Tensor::reshaped(const Shape& shape) const {
    Tensor t = *this;
    t.reshape(shape);
    return t;
}

void Tensor::fill(float value) { std::fill(data_.begin(), data_.end(), value); }

Tensor Tensor::slice_rows(int64_t start, int64_t count) const {
    if (start < 0 || count < 0 || start + count > rows()) throw std::out_of_range("tensor: slice_rows out of range");
    Shape s = shape_;
    s[0] = count;
    Tensor out(s);
    const int64_t c = cols();
    if (count > 0) std::memcpy(out.data(), data() + start * c, static_cast<size_t>(count * c) * sizeof(float));
    return out;
}

void Tensor::gather_rows(const Tensor& src, const int64_t* indices, int64_t count) {
    Shape s = src.shape();
    s[0] = count;
    resize(s);
    const int64_t c = src.cols();
    for (int64_t i = 0; i < count; ++i) {
        int64_t r = indices[i];
        if (r < 0 || r >= src.rows()) throw std::out_of_range("tensor: gather_rows index out of range");
        std::memcpy(data() + i * c, src.data() + r * c, static_cast<size_t>(c) * sizeof(float));
    }
}

}  // namespace nn
