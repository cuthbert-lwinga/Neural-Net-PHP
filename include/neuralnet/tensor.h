// N-dimensional float32 tensor, row-major and contiguous.
// The first dimension is the batch. mat() views it as a [rows = dim 0, cols = everything else]
// Eigen matrix without copying, which is how dense maths runs.
#pragma once

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace nn {

using Shape = std::vector<int64_t>;

int64_t shape_size(const Shape& shape);
std::string shape_str(const Shape& shape);

using MatRM = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using MatMap = Eigen::Map<MatRM>;
using ConstMatMap = Eigen::Map<const MatRM>;
using ArrMap = Eigen::Map<Eigen::ArrayXf>;
using ConstArrMap = Eigen::Map<const Eigen::ArrayXf>;

// Tensor memory starts on a 64-byte boundary. Eigen's vectorised loops add in an order that depends
// on where a buffer starts, so with ordinary allocation the same training run could round
// differently from one run to the next; a fixed alignment makes a seeded run repeat exactly.
template <class T>
struct AlignedAllocator {
    using value_type = T;
    static constexpr std::size_t kAlignment = 64;
    AlignedAllocator() noexcept = default;
    template <class U>
    AlignedAllocator(const AlignedAllocator<U>&) noexcept {}
    T* allocate(std::size_t n) {
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) throw std::bad_array_new_length();
        return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(kAlignment)));
    }
    void deallocate(T* p, std::size_t) noexcept { ::operator delete(p, std::align_val_t(kAlignment)); }
    template <class U>
    bool operator==(const AlignedAllocator<U>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const AlignedAllocator<U>&) const noexcept { return false; }
};
using FloatVec = std::vector<float, AlignedAllocator<float>>;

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

    // A copy of the values.
    std::vector<float> values() const { return std::vector<float>(data_.begin(), data_.end()); }

    static Tensor zeros_like(const Tensor& t) { return Tensor(t.shape_); }

private:
    Shape shape_;
    FloatVec data_;
};

}  // namespace nn
