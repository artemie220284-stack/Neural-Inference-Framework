#include "../../include/core/tensor.hpp"
#include "../../include/core/common.hpp"
#include <random>
#include <cmath>
#include <fstream>
#include <functional>
namespace neural {
    // 辅助函数
        // 验证形状
        bool is_valid_shape(const Shape& shape) {
            if (shape.empty()) return false;
            bool has_zero_batch = (shape[0] == 0);
            for (size_t i = 0; i < shape.size(); ++i) {
                if (i == 0 && has_zero_batch) {
                    // 批量维度为0是允许的（空批量）
                    continue;
                }
                if (shape[i] == 0) return false;
            }

            // 如果批量维度为0，确保整个Tensor是真正空的
            if (has_zero_batch) {
                // 空批量应该对应空数据
                return true;  // 或者添加额外检查
            }
            // for (auto dim : shape) {
            //     if (dim == 0) return false;
            // }
            return true;
        }

        // 计算元素总数

    std::size_t compute_size(const Shape& shape) {
            //std::cout << "compute_size called with shape size: " << shape.size() << std::endl;
            if (shape.empty()) return 0;

            std::size_t size = 1;
            for (auto dim : shape) {
                if (dim == 0) return 0;  // 零维度
                // 检查乘法溢出
                if (size > std::numeric_limits<std::size_t>::max() / dim) {
                    //std::cerr << "ERROR: shape size overflow" << std::endl;
                    return 0;
                }
                size *= dim;
            }
           //std::cout << "compute_size returning: " << size << std::endl;
            return size;
        }

    // 构造函数
    Tensor::Tensor(const Shape& shape)
        : shape_(shape), data_(compute_size(shape)) {
        NEURAL_ASSERT(is_valid_shape(shape), "Invalid shape");
        compute_strides();
    }

    Tensor::Tensor(const Shape& shape, const std::vector<DataType>& data)
        : shape_(shape), data_(data) {
        NEURAL_ASSERT(is_valid_shape(shape), "Invalid shape");
        NEURAL_ASSERT(data.size() == compute_size(shape),
                      "Data size does not match shape");
        compute_strides();
    }

    Tensor::Tensor(const Shape& shape, std::vector<DataType>&& data)
        : shape_(shape), data_(std::move(data)) {
        NEURAL_ASSERT(is_valid_shape(shape), "Invalid shape");
        NEURAL_ASSERT(data_.size() == compute_size(shape),
                      "Data size does not match shape");
        compute_strides();
    }

    Tensor::Tensor(std::initializer_list<DataType> values)
        : shape_({values.size()}), data_(values) {
        compute_strides();
    }

    Tensor::Tensor(std::initializer_list<std::initializer_list<DataType>> values) {
        std::cout << "Constructor called with " << values.size() << " rows" << std::endl;
        for (size_t i = 0; i < values.size(); ++i) {
            auto row = *(values.begin() + i);
            std::cout << "Row " << i << " has " << row.size() << " elements" << std::endl;
        }
        if (values.size() == 0) {
            shape_ = {0};
            compute_strides();
            return;
        }

        // 确定形状
        std::size_t rows = values.size();
        std::size_t cols = values.begin()->size();
        shape_ = {rows, cols};

        // 检查所有行长度一致
        for (const auto& row : values) {
            NEURAL_ASSERT(row.size() == cols, "Inconsistent row sizes");
        }

        // 展平数据
        data_.reserve(rows * cols);
        for (const auto& row : values) {
            data_.insert(data_.end(), row.begin(), row.end());
        }

        compute_strides();
    }

    Tensor::Tensor(std::initializer_list<int> shape): shape_(), data_() {  // 先默认构造，后面再赋值

            // 在函数体内统一初始化
            shape_ = Shape(shape.begin(), shape.end());
            NEURAL_ASSERT(is_valid_shape(shape_), "Invalid shape");

            std::size_t sz = compute_size(shape_);
            data_.resize(sz);

            compute_strides();
            //std::cout << "Tensor created successfully" << std::endl;
        }
    // 拷贝构造函数
    Tensor::Tensor(const Tensor& other)
        : shape_(other.shape_), data_(other.data_), strides_(other.strides_) {}

    // 移动构造函数
    Tensor::Tensor(Tensor&& other) noexcept
        : shape_(std::move(other.shape_)),
          data_(std::move(other.data_)),
          strides_(std::move(other.strides_)) {}

    // 赋值运算符
    Tensor& Tensor::operator=(const Tensor& other) {
        if (this != &other) {
            shape_ = other.shape_;
            data_ = other.data_;
            strides_ = other.strides_;
        }
        return *this;
    }

    Tensor& Tensor::operator=(Tensor&& other) noexcept {
        if (this != &other) {
            shape_ = std::move(other.shape_);
            data_ = std::move(other.data_);
            strides_ = std::move(other.strides_);
        }
        return *this;
    }

    // 计算strides
    void Tensor::compute_strides() {
        strides_.resize(shape_.size());
        if (shape_.empty()) return;

        strides_.back() = 1;
        for (int i = shape_.size() - 2; i >= 0; --i) {
            strides_[i] = strides_[i + 1] * shape_[i + 1];
        }
    }

    // 计算线性索引
    std::size_t Tensor::compute_index(const std::vector<std::size_t>& indices) const {
        std::size_t index = 0;
        for (std::size_t i = 0; i < indices.size(); ++i) {
            index += indices[i] * strides_[i];
        }
        return index;
    }

    // 验证索引
    void Tensor::validate_index(const std::vector<std::size_t>& indices) const {
        NEURAL_ASSERT(indices.size() == shape_.size(),
                      "Index dimension mismatch");
        for (std::size_t i = 0; i < indices.size(); ++i) {
            NEURAL_ASSERT(indices[i] < shape_[i], "Index out of bounds");
        }
    }

    // 元素访问
    DataType& Tensor::operator[](std::size_t index) {
        NEURAL_ASSERT(index < data_.size(), "Index out of bounds");
        return data_[index];
    }

    const DataType& Tensor::operator[](std::size_t index) const {
        NEURAL_ASSERT(index < data_.size(), "Index out of bounds");
        return data_[index];
    }

    DataType& Tensor::operator()(const std::vector<std::size_t>& indices) {
        validate_index(indices);
        return data_[compute_index(indices)];
    }

    const DataType& Tensor::operator()(const std::vector<std::size_t>& indices) const {
        validate_index(indices);
        return data_[compute_index(indices)];
    }

    // 简化访问
    DataType& Tensor::operator()(std::size_t i) {
        NEURAL_ASSERT(ndim() == 1, "Tensor is not 1D");
        NEURAL_ASSERT(i < shape_[0], "Index out of bounds");
        return data_[i];
    }

    DataType& Tensor::operator()(std::size_t i, std::size_t j) {
        NEURAL_ASSERT(ndim() == 2, "Tensor is not 2D");
        NEURAL_ASSERT(i < shape_[0] && j < shape_[1], "Index out of bounds");
        return data_[i * strides_[0] + j];
    }

    DataType& Tensor::operator()(std::size_t i, std::size_t j, std::size_t k) {
        NEURAL_ASSERT(ndim() == 3, "Tensor is not 3D");
        NEURAL_ASSERT(i < shape_[0] && j < shape_[1] && k < shape_[2],
                      "Index out of bounds");
        return data_[i * strides_[0] + j * strides_[1] + k];
    }

    DataType& Tensor::operator()(std::size_t i, std::size_t j, std::size_t k, std::size_t l) {
        NEURAL_ASSERT(ndim() == 4, "Tensor is not 4D");
        NEURAL_ASSERT(i < shape_[0] && j < shape_[1] && k < shape_[2] && l < shape_[3],
                      "Index out of bounds");
        return data_[i * strides_[0] + j * strides_[1] + k * strides_[2] + l];
    }

    const DataType& Tensor::operator()(std::size_t i) const {
        NEURAL_ASSERT(ndim() == 1, "Tensor is not 1D");
        NEURAL_ASSERT(i < shape_[0], "Index out of bounds");
        return data_[i];
    }

    const DataType& Tensor::operator()(std::size_t i, std::size_t j) const {
        NEURAL_ASSERT(ndim() == 2, "Tensor is not 2D");
        NEURAL_ASSERT(i < shape_[0] && j < shape_[1], "Index out of bounds");
        return data_[i * strides_[0] + j];
    }

    const DataType& Tensor::operator()(std::size_t i, std::size_t j, std::size_t k) const {
        NEURAL_ASSERT(ndim() == 3, "Tensor is not 3D");
        NEURAL_ASSERT(i < shape_[0] && j < shape_[1] && k < shape_[2],
                      "Index out of bounds");
        return data_[i * strides_[0] + j * strides_[1] + k];
    }

    const DataType& Tensor::operator()(std::size_t i, std::size_t j, std::size_t k, std::size_t l) const {
        NEURAL_ASSERT(ndim() == 4, "Tensor is not 4D");
        NEURAL_ASSERT(i < shape_[0] && j < shape_[1] && k < shape_[2] && l < shape_[3],
                      "Index out of bounds");
        return data_[i * strides_[0] + j * strides_[1] + k * strides_[2] + l];
    }


    // 形状操作
    Tensor Tensor::reshape(const Shape& new_shape) const {
        std::size_t new_size = compute_size(new_shape);
        NEURAL_ASSERT(new_size == size(), "Reshape size mismatch");

        Tensor result(*this);  // 共享数据
        result.shape_ = new_shape;
        result.compute_strides();
        return result;
    }

    Tensor Tensor::flatten() const {
        return reshape({size()});
    }

    Tensor Tensor::transpose() const {
        NEURAL_ASSERT(ndim() == 2, "Transpose only works for 2D tensors");

        // Tensor result({shape_[1], shape_[0]});
        Tensor result(Shape{shape_[1], shape_[0]});
        for (std::size_t i = 0; i < shape_[0]; ++i) {
            for (std::size_t j = 0; j < shape_[1]; ++j) {
                result(j, i) = (*this)(i, j);
            }
        }
        return result;
    }

    Tensor Tensor::transpose(const std::vector<std::size_t>& axes) const {
        NEURAL_ASSERT(axes.size() == ndim(), "Axes size mismatch");

        // 检查axes是否合法排列
        std::vector<bool> used(ndim(), false);
        for (auto axis : axes) {
            NEURAL_ASSERT(axis < ndim(), "Invalid axis");
            NEURAL_ASSERT(!used[axis], "Duplicate axis");
            used[axis] = true;
        }

        // 计算新形状
        Shape new_shape(ndim());
        for (std::size_t i = 0; i < ndim(); ++i) {
            new_shape[i] = shape_[axes[i]];
        }

        Tensor result(new_shape);

        // 复制数据（使用通用方法）
        std::vector<std::size_t> old_indices(ndim(), 0);
        std::vector<std::size_t> new_indices(ndim(), 0);

        // 递归遍历所有元素
        std::function<void(int)> copy_recursive = [&](int dim) {
            if (dim == ndim()) {
                // 计算新旧索引
                for (std::size_t i = 0; i < ndim(); ++i) {
                    new_indices[i] = old_indices[axes[i]];
                }
                result(new_indices) = (*this)(old_indices);
            } else {
                for (old_indices[dim] = 0; old_indices[dim] < shape_[dim]; ++old_indices[dim]) {
                    copy_recursive(dim + 1);
                }
            }
        };

        copy_recursive(0);
        return result;
    }


// 矩阵乘法
Tensor Tensor::matmul(const Tensor& other) const {
    NEURAL_ASSERT(ndim() == 2 && other.ndim() == 2, 
                  "matmul requires 2D tensors");
    NEURAL_ASSERT(shape_[1] == other.shape_[0], 
                  "Matrix dimension mismatch");
    
    std::size_t m = shape_[0];
    std::size_t n = shape_[1];
    std::size_t p = other.shape_[1];
    
    Tensor result(Shape{m, p});
    
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t k = 0; k < n; ++k) {
            DataType aik = (*this)(i, k);
            for (std::size_t j = 0; j < p; ++j) {
                result(i, j) += aik * other(k, j);
            }
        }
    }
    
    return result;
}

// 逐元素运算
Tensor Tensor::add(const Tensor& other) const {
    NEURAL_ASSERT(shape_equal(other), "Shape mismatch for addition");
    
    Tensor result(shape_);
    for (std::size_t i = 0; i < data_.size(); ++i) {
        result.data_[i] = data_[i] + other.data_[i];
    }
    return result;
}

Tensor Tensor::sub(const Tensor& other) const {
    NEURAL_ASSERT(shape_equal(other), "Shape mismatch for subtraction");
    
    Tensor result(shape_);
    for (std::size_t i = 0; i < data_.size(); ++i) {
        result.data_[i] = data_[i] - other.data_[i];
    }
    return result;
}

Tensor Tensor::mul(const Tensor& other) const {
    NEURAL_ASSERT(shape_equal(other), "Shape mismatch for multiplication");
    
    Tensor result(shape_);
    for (std::size_t i = 0; i < data_.size(); ++i) {
        result.data_[i] = data_[i] * other.data_[i];
    }
    return result;
}

Tensor Tensor::div(const Tensor& other) const {
    NEURAL_ASSERT(shape_equal(other), "Shape mismatch for division");
    
    Tensor result(shape_);
    for (std::size_t i = 0; i < data_.size(); ++i) {
        // NEURAL_ASSERT(std::abs(other.data_[i]) > 1e-8, "Division by zero");

        NEURAL_ASSERT(std::abs(other.data_[i]) > static_cast<DataType>(1e-8), "Division by zero");
        result.data_[i] = data_[i] / other.data_[i];
    }
    return result;
}

// 标量运算
Tensor Tensor::add_scalar(DataType scalar) const {
    Tensor result(shape_);
    for (std::size_t i = 0; i < data_.size(); ++i) {
        result.data_[i] = data_[i] + scalar;
    }
    return result;
}

Tensor Tensor::mul_scalar(DataType scalar) const {
    Tensor result(shape_);
    for (std::size_t i = 0; i < data_.size(); ++i) {
        result.data_[i] = data_[i] * scalar;
    }
    return result;
}

// 激活函数
Tensor Tensor::relu() const {
    Tensor result(shape_);
    for (std::size_t i = 0; i < data_.size(); ++i) {
        result.data_[i] = std::max(data_[i], DataType(0));
    }
    return result;
}

Tensor Tensor::softmax(int axis) const {
    NEURAL_ASSERT(ndim() >= 1, "Tensor must have at least 1 dimension");
    
    if (axis == -1) axis = ndim() - 1;
    NEURAL_ASSERT(axis >= 0 && axis < ndim(), "Invalid axis");
    
    // 计算最大值（数值稳定性）
    Tensor max_vals = *this;
    std::size_t dim_size = shape_[axis];
    
    // 简化实现：对整个张量做softmax
    Tensor result(shape_);
    DataType sum_exp = 0;
    
    // 计算指数和
    for (std::size_t i = 0; i < data_.size(); ++i) {
        // result.data_[i] = std::exp(data_[i]);
        result.data_[i] = static_cast<DataType>(std::exp(data_[i]));
        sum_exp += result.data_[i];
    }
    
    // 归一化
    for (std::size_t i = 0; i < data_.size(); ++i) {
        result.data_[i] /= sum_exp;
    }
    
    return result;
}

// 统计
DataType Tensor::sum() const {
    DataType total = 0;
    for (auto val : data_) {
        total += val;
    }
    return total;
}

DataType Tensor::max() const {
    NEURAL_ASSERT(!data_.empty(), "Tensor is empty");
    DataType max_val = data_[0];
    for (auto val : data_) {
        if (val > max_val) max_val = val;
    }
    return max_val;
}

DataType Tensor::min() const {
    NEURAL_ASSERT(!data_.empty(), "Tensor is empty");
    DataType min_val = data_[0];
    for (auto val : data_) {
        if (val < min_val) min_val = val;
    }
    return min_val;
}

// 比较
bool Tensor::shape_equal(const Tensor& other) const {
    if (shape_.size() != other.shape_.size()) return false;
    for (std::size_t i = 0; i < shape_.size(); ++i) {
        if (shape_[i] != other.shape_[i]) return false;
    }
    return true;
}

bool Tensor::data_equal(const Tensor& other, DataType epsilon) const {
    if (!shape_equal(other)) return false;
    for (std::size_t i = 0; i < data_.size(); ++i) {
        if (std::abs(data_[i] - other.data_[i]) > epsilon) return false;
    }
    return true;
}

// 填充
void Tensor::fill(DataType value) {
    std::fill(data_.begin(), data_.end(), value);
}

// 随机初始化
void Tensor::random_normal(DataType mean, DataType stddev) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<DataType> dist(mean, stddev);
    
    for (auto& val : data_) {
        val = dist(gen);
    }
}

Tensor& Tensor::random_uniform(DataType low, DataType high) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<DataType> dist(low, high);
    
    for (auto& val : data_) {
        val = dist(gen);
    }

        return *this;
}

// 序列化
void Tensor::save_to_file(const std::string& filename) const {
    std::ofstream file(filename, std::ios::binary);
    NEURAL_ASSERT(file.is_open(), "Failed to open file for writing");
    
    // 保存维度
    std::size_t ndim = shape_.size();
    file.write(reinterpret_cast<const char*>(&ndim), sizeof(ndim));
    
    // 保存形状
    for (auto dim : shape_) {
        file.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    }
    
    // 保存数据
    file.write(reinterpret_cast<const char*>(data_.data()), 
               data_.size() * sizeof(DataType));
}

Tensor Tensor::load_from_file(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    NEURAL_ASSERT(file.is_open(), "Failed to open file for reading");
    
    // 读取维度
    std::size_t ndim;
    file.read(reinterpret_cast<char*>(&ndim), sizeof(ndim));
    
    // 读取形状
    Shape shape(ndim);
    for (std::size_t i = 0; i < ndim; ++i) {
        file.read(reinterpret_cast<char*>(&shape[i]), sizeof(shape[i]));
    }
    
    // 读取数据
    std::size_t size = compute_size(shape);
    std::vector<DataType> data(size);
    file.read(reinterpret_cast<char*>(data.data()), size * sizeof(DataType));
    
    return Tensor(shape, std::move(data));
}

// 全局运算符重载
Tensor operator+(const Tensor& a, const Tensor& b) {
    return a.add(b);
}

Tensor operator-(const Tensor& a, const Tensor& b) {
    return a.sub(b);
}

Tensor operator*(const Tensor& a, const Tensor& b) {
    return a.mul(b);
}

Tensor operator/(const Tensor& a, const Tensor& b) {
    return a.div(b);
}

Tensor operator+(const Tensor& a, DataType scalar) {
    return a.add_scalar(scalar);
}

Tensor operator*(const Tensor& a, DataType scalar) {
    return a.mul_scalar(scalar);
}

// 实用函数
Tensor zeros(const Shape& shape) {
    Tensor result(shape);
    result.fill(0);
    return result;
}

Tensor ones(const Shape& shape) {
    Tensor result(shape);
    result.fill(1);
    return result;
}

Tensor eye(std::size_t n) {
    Tensor result(Shape{n, n});
    for (std::size_t i = 0; i < n; ++i) {
        // result(i, i) = 1;
        result(i, i) = static_cast<DataType>(1);
    }
    return result;
}

} // namespace neural
