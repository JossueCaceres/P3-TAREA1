#include "Tensor.h"
#include <algorithm>
#include <random>

size_t Tensor::calculateSize(const std::vector<size_t>& shape) {
    size_t s = 1;
    for (size_t d : shape) s *= d;
    return s;
}

Tensor::Tensor(const std::vector<size_t>& shape, double* data_ptr, size_t size, bool own_mem)
    : shape(shape), data(data_ptr), total_size(size), owns_memory(own_mem) {}

Tensor::Tensor(const std::vector<size_t>& shape, const std::vector<double>& values)
    : shape(shape), owns_memory(true) {
    total_size = calculateSize(shape);
    if (values.size() != total_size) throw std::invalid_argument("Size mismatch");
    data = new double[total_size];
    std::copy(values.begin(), values.end(), data);
}

Tensor::Tensor(const Tensor& other) : shape(other.shape), total_size(other.total_size), owns_memory(true) {
    data = new double[total_size];
    std::copy(other.data, other.data + total_size, data);
}

Tensor::Tensor(Tensor&& other) noexcept : shape(std::move(other.shape)), data(other.data), total_size(other.total_size), owns_memory(other.owns_memory) {
    other.data = nullptr;
}

Tensor& Tensor::operator=(const Tensor& other) {
    if (this != &other) {
        if (owns_memory) delete[] data;
        shape = other.shape;
        total_size = other.total_size;
        data = new double[total_size];
        std::copy(other.data, other.data + total_size, data);
        owns_memory = true;
    }
    return *this;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        if (owns_memory) delete[] data;
        shape = std::move(other.shape);
        total_size = other.total_size;
        data = new double[total_size];
        std::copy(other.data, other.data + total_size, data);
        owns_memory = true;
    }
    return *this;
}

Tensor::~Tensor() {
    if (owns_memory && data) delete[] data;
}

Tensor Tensor::zeros(const std::vector<size_t>& shape) {
    return Tensor(shape, std::vector<double>(calculateSize(shape), 0.0));
}

Tensor Tensor::ones(const std::vector<size_t>& shape) {
    return Tensor(shape, std::vector<double>(calculateSize(shape), 1.0));
}

Tensor Tensor::random(const std::vector<size_t>& shape, double min, double max) {
    size_t sz = calculateSize(shape);
    std::vector<double> vals(sz);
    std::mt19937 gen(std::random_device{}());
    std::uniform_real_distribution<> dis(min, max);
    for (auto& v : vals) v = dis(gen);
    return Tensor(shape, vals);
}

Tensor Tensor::arange(size_t start, size_t end) {
    std::vector<double> vals;
    for (size_t i = start; i < end; i++) vals.push_back(i);
    return Tensor({vals.size()}, vals);
}

Tensor Tensor::concat(const std::vector<Tensor>& tensors, size_t axis) {
    std::vector<size_t> ns = tensors[0].shape;
    ns[axis] = 0;
    for (auto& t : tensors) ns[axis] += t.shape[axis];
    std::vector<double> res;
    for (auto& t : tensors) {
        res.insert(res.end(), t.data, t.data + t.total_size);
    }
    return Tensor(ns, res);
}

Tensor Tensor::view(const std::vector<size_t>& new_shape) const {
    if (calculateSize(new_shape) != total_size) throw std::invalid_argument("View size mismatch");
    std::vector<double> cpy(data, data + total_size);
    return Tensor(new_shape, cpy);
}

Tensor Tensor::unsqueeze(size_t axis) const {
    std::vector<size_t> ns = shape;
    ns.insert(ns.begin() + axis, 1);
    std::vector<double> cpy(data, data + total_size);
    return Tensor(ns, cpy);
}

Tensor Tensor::operator+(const Tensor& other) const {
    std::vector<double> res(total_size);
    for (size_t i = 0; i < total_size; i++) res[i] = data[i] + other.data[i];
    return Tensor(shape, res);
}

Tensor Tensor::operator-(const Tensor& other) const {
    std::vector<double> res(total_size);
    for (size_t i = 0; i < total_size; i++) res[i] = data[i] - other.data[i];
    return Tensor(shape, res);
}

Tensor Tensor::operator*(const Tensor& other) const {
    std::vector<double> res(total_size);
    for (size_t i = 0; i < total_size; i++) res[i] = data[i] * other.data[i];
    return Tensor(shape, res);
}

Tensor Tensor::operator*(double scalar) const {
    std::vector<double> res(total_size);
    for (size_t i = 0; i < total_size; i++) res[i] = data[i] * scalar;
    return Tensor(shape, res);
}

Tensor Tensor::apply(const TensorTransform& transform) const {
    return transform.apply(*this);
}

Tensor ReLU::apply(const Tensor& t) const {
    std::vector<double> res(t.getTotalSize());
    for (size_t i = 0; i < t.getTotalSize(); i++) res[i] = std::max(0.0, t.getData()[i]);
    return Tensor(t.getShape(), res);
}

Tensor Sigmoid::apply(const Tensor& t) const {
    std::vector<double> res(t.getTotalSize());
    for (size_t i = 0; i < t.getTotalSize(); i++) res[i] = 1.0 / (1.0 + std::exp(-t.getData()[i]));
    return Tensor(t.getShape(), res);
}

Tensor dot(const Tensor& a, const Tensor& b) {
    double res = 0;
    for (size_t i = 0; i < a.getTotalSize(); i++) res += a.getData()[i] * b.getData()[i];
    return Tensor({1}, {res});
}

Tensor matmul(const Tensor& a, const Tensor& b) {
    auto as = a.getShape();
    auto bs = b.getShape();
    size_t m = as[0], k = as[1], n = bs[1];
    std::vector<double> res(m * n, 0.0);
    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < n; j++) {
            for (size_t p = 0; p < k; p++) {
                res[i * n + j] += a.getData()[i * k + p] * b.getData()[p * n + j];
            }
        }
    }
    return Tensor({m, n}, res);
}







