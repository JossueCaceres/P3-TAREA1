#ifndef TENSOR_H
#define TENSOR_H

#include <vector>
#include <stdexcept>
#include <cmath>

class Tensor;

class TensorTransform {
public:
    virtual Tensor apply(const Tensor& t) const = 0;
    virtual ~TensorTransform() = default;
};

class Tensor {
private:
    std::vector<size_t> shape;
    double* data;
    size_t total_size;
    bool owns_memory;

    static size_t calculateSize(const std::vector<size_t>& shape);

    Tensor(const std::vector<size_t>& shape, double* data_ptr, size_t size, bool own_mem);

public:
    Tensor(const std::vector<size_t>& shape, const std::vector<double>& values);

    Tensor(const Tensor& other);
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(const Tensor& other);
    Tensor& operator=(Tensor&& other) noexcept;
    ~Tensor();

    static Tensor zeros(const std::vector<size_t>& shape);
    static Tensor ones(const std::vector<size_t>& shape);
    static Tensor random(const std::vector<size_t>& shape, double min, double max);
    static Tensor arange(size_t start, size_t end);
    static Tensor concat(const std::vector<Tensor>& tensors, size_t axis);

    Tensor view(const std::vector<size_t>& new_shape) const;
    Tensor unsqueeze(size_t axis) const;

    Tensor operator+(const Tensor& other) const;
    Tensor operator-(const Tensor& other) const;
    Tensor operator*(const Tensor& other) const;
    Tensor operator*(double scalar) const;

    Tensor apply(const TensorTransform& transform) const;

    const std::vector<size_t>& getShape() const { return shape; }
    const double* getData() const { return data; }
    size_t getTotalSize() const { return total_size; }

    friend Tensor dot(const Tensor& a, const Tensor& b);
    friend Tensor matmul(const Tensor& a, const Tensor& b);
};

class ReLU : public TensorTransform {
public:
    Tensor apply(const Tensor& t) const override;
};

class Sigmoid : public TensorTransform {
public:
    Tensor apply(const Tensor& t) const override;
};

Tensor dot(const Tensor& a, const Tensor& b);
Tensor matmul(const Tensor& a, const Tensor& b);

#endif




