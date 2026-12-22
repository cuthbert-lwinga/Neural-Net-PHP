// N-dimensional float32 tensor, row-major and contiguous.
// The first dimension is the batch. mat() views it as a [rows = dim 0, cols = everything else]
// Eigen matrix without copying, which is how dense maths runs.
#pragma once

#include <Eigen/Core>

#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace glnn {

using Shape = std::vector<int64_t>;

int64_t shape_size(const Shape& shape);
std::string shape_str(const Shape& shape);

using MatRM = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using MatMap = Eigen::Map<MatRM>;
using ConstMatMap = Eigen::Map<const MatRM>;
using ArrMap = Eigen::Map<Eigen::ArrayXf>;
using ConstArrMap = Eigen::Map<const Eigen::ArrayXf>;

class Tensor {
public:
    Tensor() = default;
    explicit Tensor(Shape shape, float fill = 0.0f);
    Tensor(Shape shape, std::vector<float> values);
    Tensor(std::initializer_list<int64_t> shape) : Tensor(Shape(shape)) {}

    const Shape& shape() const { return shape_; }
    int ndim() const { return static_cast<int>(shape_.size()); }
    int64_t dim(int i) const;           // negative i counts from the end
    int64_t size() const { return static_cast<int64_t>(data_.size()); }
    bool empty() const { return data_.empty(); }

    // 2-D view: rows = first dim, cols = product of the rest.
    int64_t rows() const { return shape_.empty() ? 0 : shape_[0]; }
    int64_t cols() const { return rows() == 0 ? 0 : size() / rows(); }

    float* data() { return data_.data(); }
    const float* data() const { return data_.data(); }
    float& operator[](int64_t i) { return data_[static_cast<size_t>(i)]; }
    float operator[](int64_t i) const { return data_[static_cast<size_t>(i)]; }
    float& at(int64_t r, int64_t c) { return data_[static_cast<size_t>(r * cols() + c)]; }
    float at(int64_t r, int64_t c) const { return data_[static_cast<size_t>(r * cols() + c)]; }

    // Change shape. resize() reuses memory where it can (buffers between batches);
    // reshape() keeps the values and needs the same element count.
    void resize(const Shape& shape);
    void reshape(const Shape& shape);
    Tensor reshaped(const Shape& shape) const;

    void fill(float value);
    void zero() { fill(0.0f); }

    MatMap mat() { return MatMap(data_.data(), rows(), cols()); }
    ConstMatMap mat() const { return ConstMatMap(data_.data(), rows(), cols()); }
    ArrMap arr() { return ArrMap(data_.data(), size()); }
    ConstArrMap arr() const { return ConstArrMap(data_.data(), size()); }

    // Rows [start, start + count) as a new tensor (copy).
    Tensor slice_rows(int64_t start, int64_t count) const;
    // Copy the given rows of src into this tensor (resized to fit). Used for shuffled batches.
    void gather_rows(const Tensor& src, const int64_t* indices, int64_t count);

    std::vector<float>& values() { return data_; }
    const std::vector<float>& values() const { return data_; }

    static Tensor zeros_like(const Tensor& t) { return Tensor(t.shape_); }

private:
    Shape shape_;
    std::vector<float> data_;
};

}  // namespace glnn
