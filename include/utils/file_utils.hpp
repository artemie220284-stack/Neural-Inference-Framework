#ifndef NEURAL_FILE_UTILS_HPP
#define NEURAL_FILE_UTILS_HPP

#include <string>
#include <vector>
#include <fstream>
#include <cstdint>

namespace neural {

class FileUtils {
public:
    // 检查文件是否存在
    static bool file_exists(const std::string& path);
    
    // 创建目录
    static bool create_directory(const std::string& path);
    
    // 读取整个文件到字节数组
    static std::vector<uint8_t> read_binary_file(const std::string& path);
    
    // 写入字节数组到文件
    static bool write_binary_file(const std::string& path, 
                                  const std::vector<uint8_t>& data);
    
    // 读取二进制数据（模板函数）
    template<typename T>
    static T read_binary(std::ifstream& file) {
        T value;
        file.read(reinterpret_cast<char*>(&value), sizeof(T));
        return value;
    }
    
    // 写入二进制数据（模板函数）
    template<typename T>
    static void write_binary(std::ofstream& file, const T& value) {
        file.write(reinterpret_cast<const char*>(&value), sizeof(T));
    }
    
    // 读取字符串（以null结尾）
    static std::string read_string(std::ifstream& file);
    
    // 写入字符串（以null结尾）
    static void write_string(std::ofstream& file, const std::string& str);
    
    // 读取形状
    static std::vector<std::size_t> read_shape(std::ifstream& file);
    
    // 写入形状
    static void write_shape(std::ofstream& file, const std::vector<std::size_t>& shape);
    
    // 文件路径处理
    static std::string join_path(const std::string& dir, const std::string& filename);
    static std::string get_extension(const std::string& path);
    static std::string get_filename(const std::string& path);
    static std::string get_directory(const std::string& path);
    
    // 模型文件扩展名
    static constexpr const char* MODEL_EXTENSION = ".neural";
    static constexpr const char* WEIGHTS_EXTENSION = ".weights";
};

} // namespace neural

#endif // NEURAL_FILE_UTILS_HPP
