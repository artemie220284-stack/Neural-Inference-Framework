#ifndef NEURAL_TENSOR_HPP
#define NEURAL_TENSOR_HPP

#include "common.hpp"
#include <initializer_list>
#include <algorithm>
#include <numeric>

namespace neural {

class Tensor {
public:
    // 构造函数
    Tensor() = default;
    explicit Tensor(const Shape& shape);
    Tensor(const Shape& shape, const std::vector<DataType>& data);
    Tensor(const Shape& shape, std::vector<DataType>&& data);
    explicit Tensor(std::initializer_list<int> shape);
    // 从初始值列表创建
    Tensor(std::initializer_list<DataType> values);
    Tensor(std::initializer_list<std::initializer_list<DataType>> values);
    static Tensor load_from_stream(std::ifstream& file);
    void save_to_stream(std::ofstream& file) const;
    // 拷贝/移动构造函数
    Tensor(const Tensor& other);
    Tensor(Tensor&& other) noexcept;
    
    // 赋值运算符
    Tensor& operator=(const Tensor& other);
    Tensor& operator=(Tensor&& other) noexcept;
    
    // 析构函数
    ~Tensor() = default;
    
    // 基本属性
    const Shape& shape() const { return shape_; }
    std::size_t ndim() const { return shape_.size(); }
    std::size_t size() const { return data_.size(); }
    bool empty() const { return data_.empty(); }
    
    // 数据访问
    DataType* data() { return data_.data(); }
    const DataType* data() const { return data_.data(); }
    std::vector<DataType>& vec() { return data_; }
    const std::vector<DataType>& vec() const { return data_; }
    
    // 元素访问
    DataType& operator[](std::size_t index);
    const DataType& operator[](std::size_t index) const;
    DataType& operator()(const std::vector<std::size_t>& indices);
    const DataType& operator()(const std::vector<std::size_t>& indices) const;
    
    // 简化访问（针对常用维度）
    DataType& operator()(std::size_t i);
    DataType& operator()(std::size_t i, std::size_t j);
    DataType& operator()(std::size_t i, std::size_t j, std::size_t k);
    DataType& operator()(std::size_t i, std::size_t j, std::size_t k, std::size_t l);

    const DataType& operator()(std::size_t i) const;
    const DataType& operator()(std::size_t i, std::size_t j) const;
    const DataType& operator()(std::size_t i, std::size_t j, std::size_t k) const;
    const DataType& operator()(std::size_t i, std::size_t j, std::size_t k, std::size_t l) const;
    // 形状操作
    Tensor reshape(const Shape& new_shape) const;
    Tensor flatten() const;
    Tensor transpose() const;  // 2D转置
    Tensor transpose(const std::vector<std::size_t>& axes) const;
    
    // 数学运算
    Tensor matmul(const Tensor& other) const;
    Tensor add(const Tensor& other) const;
    Tensor sub(const Tensor& other) const;
    Tensor mul(const Tensor& other) const;
    Tensor div(const Tensor& other) const;
    
    // 标量运算
    Tensor add_scalar(DataType scalar) const;
    Tensor mul_scalar(DataType scalar) const;
    
    // 激活函数（可以直接在Tensor上实现）
    Tensor relu() const;
    Tensor softmax(int axis = -1) const;
    
    // 统计
    DataType sum() const;
    DataType max() const;
    DataType min() const;
    
    // 比较
    bool shape_equal(const Tensor& other) const;
    bool data_equal(const Tensor& other, DataType epsilon = 1e-5) const;
    
    // 实用函数
    void fill(DataType value);
    void random_normal(DataType mean = 0.0, DataType stddev = 1.0);
    Tensor& random_uniform(DataType low = 0.0, DataType high = 1.0);
    
    // 序列化
    void save_to_file(const std::string& filename) const;
    static Tensor load_from_file(const std::string& filename);
    
private:
    // 计算strides
    void compute_strides();
    
    // 计算线性索引
    std::size_t compute_index(const std::vector<std::size_t>& indices) const;
    
    // 验证索引
    void validate_index(const std::vector<std::size_t>& indices) const;
    
    // 验证形状
    static void validate_shape(const Shape& shape);
    
private:
    std::vector<DataType> data_;
    Shape shape_;
    std::vector<std::size_t> strides_;
};

// 运算符重载（全局函数）
Tensor operator+(const Tensor& a, const Tensor& b);
Tensor operator-(const Tensor& a, const Tensor& b);
Tensor operator*(const Tensor& a, const Tensor& b);
Tensor operator/(const Tensor& a, const Tensor& b);
Tensor operator+(const Tensor& a, DataType scalar);
Tensor operator*(const Tensor& a, DataType scalar);

// 实用函数
Tensor zeros(const Shape& shape);
Tensor ones(const Shape& shape);
Tensor eye(std::size_t n);

} // namespace neural

#endif // NEURAL_TENSOR_HPP
