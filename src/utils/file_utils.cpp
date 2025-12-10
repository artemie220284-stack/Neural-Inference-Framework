#include "../../include/utils/file_utils.hpp"
#include <sys/stat.h>
#include <cstring>
#include <algorithm>

#include "core/common.hpp"

#ifdef _WIN32
#include <direct.h>
#else
#include <sys/types.h>
#include <unistd.h>
#endif

namespace neural {

bool FileUtils::file_exists(const std::string& path) {
    struct stat buffer;
    return (stat(path.c_str(), &buffer) == 0);
}

bool FileUtils::create_directory(const std::string& path) {
#ifdef _WIN32
    return _mkdir(path.c_str()) == 0;
#else
    return mkdir(path.c_str(), 0755) == 0;
#endif
}

std::vector<uint8_t> FileUtils::read_binary_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        throw NeuralException("Cannot open file: " + path);
    }
    
    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    
    std::vector<uint8_t> buffer(size);
    if (!file.read(reinterpret_cast<char*>(buffer.data()), size)) {
        throw NeuralException("Failed to read file: " + path);
    }
    
    return buffer;
}

bool FileUtils::write_binary_file(const std::string& path, 
                                  const std::vector<uint8_t>& data) {
    std::ofstream file(path, std::ios::binary);
    if (!file.is_open()) {
        return false;
    }
    
    file.write(reinterpret_cast<const char*>(data.data()), data.size());
    return !file.fail();
}

std::string FileUtils::read_string(std::ifstream& file) {
    std::string str;
    char ch;
    while (file.get(ch) && ch != '\0') {
        str += ch;
    }
    return str;
}

void FileUtils::write_string(std::ofstream& file, const std::string& str) {
    file.write(str.c_str(), str.size() + 1);  // 包含null终止符
}

std::vector<std::size_t> FileUtils::read_shape(std::ifstream& file) {
    std::size_t ndim;
    file.read(reinterpret_cast<char*>(&ndim), sizeof(ndim));
    
    std::vector<std::size_t> shape(ndim);
    for (std::size_t i = 0; i < ndim; ++i) {
        file.read(reinterpret_cast<char*>(&shape[i]), sizeof(shape[i]));
    }
    
    return shape;
}

void FileUtils::write_shape(std::ofstream& file, const std::vector<std::size_t>& shape) {
    std::size_t ndim = shape.size();
    file.write(reinterpret_cast<const char*>(&ndim), sizeof(ndim));
    
    for (std::size_t dim : shape) {
        file.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    }
}

std::string FileUtils::join_path(const std::string& dir, const std::string& filename) {
    if (dir.empty()) return filename;
    
#ifdef _WIN32
    char separator = '\\';
#else
    char separator = '/';
#endif
    
    if (dir.back() == separator) {
        return dir + filename;
    } else {
        return dir + separator + filename;
    }
}

std::string FileUtils::get_extension(const std::string& path) {
    std::size_t dot_pos = path.find_last_of('.');
    if (dot_pos == std::string::npos) {
        return "";
    }
    return path.substr(dot_pos);
}

std::string FileUtils::get_filename(const std::string& path) {
#ifdef _WIN32
    char separator = '\\';
#else
    char separator = '/';
#endif
    
    std::size_t sep_pos = path.find_last_of(separator);
    if (sep_pos == std::string::npos) {
        return path;
    }
    return path.substr(sep_pos + 1);
}

std::string FileUtils::get_directory(const std::string& path) {
#ifdef _WIN32
    char separator = '\\';
#else
    char separator = '/';
#endif
    
    std::size_t sep_pos = path.find_last_of(separator);
    if (sep_pos == std::string::npos) {
        return ".";
    }
    return path.substr(0, sep_pos);
}

} // namespace neural
