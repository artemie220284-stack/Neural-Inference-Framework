#include "../../include/utils/mnist_loader.hpp"
#include "../../include/utils/file_utils.hpp"
#include <fstream>
#include <iostream>
#include <cmath>

namespace neural {

int MNISTLoader::reverse_int(int i) {
    unsigned char ch1, ch2, ch3, ch4;
    ch1 = i & 255;
    ch2 = (i >> 8) & 255;
    ch3 = (i >> 16) & 255;
    ch4 = (i >> 24) & 255;
    return ((int)ch1 << 24) + ((int)ch2 << 16) + ((int)ch3 << 8) + ch4;
}

MNISTFileInfo MNISTLoader::read_image_file_header(const std::string& image_file) {
    MNISTFileInfo info;
    info.filename = image_file;
    info.exists = false;
    info.is_valid = false;

    if (!FileUtils::file_exists(image_file)) {
        info.error_message = "File does not exist";
        return info;
    }

    info.exists = true;

    // 获取文件大小
    try {
        auto file_data = FileUtils::read_binary_file(image_file);
        info.file_size = file_data.size();
    } catch (...) {
        info.error_message = "Cannot read file size";
        return info;
    }

    // 打开文件读取头部信息
    std::ifstream file(image_file, std::ios::binary);
    if (!file.is_open()) {
        info.error_message = "Cannot open file for reading";
        return info;
    }

    try {
        // 读取魔数
        file.read(reinterpret_cast<char*>(&info.magic_number), sizeof(info.magic_number));
        info.magic_number = reverse_int(info.magic_number);

        // 读取项目数量
        file.read(reinterpret_cast<char*>(&info.item_count), sizeof(info.item_count));
        info.item_count = reverse_int(info.item_count);

        // 读取行数
        file.read(reinterpret_cast<char*>(&info.rows), sizeof(info.rows));
        info.rows = reverse_int(info.rows);

        // 读取列数
        file.read(reinterpret_cast<char*>(&info.cols), sizeof(info.cols));
        info.cols = reverse_int(info.cols);

        // 验证魔数
        if (info.magic_number != 2051) {
            info.error_message = "Invalid magic number for image file (expected 2051, got " +
                                std::to_string(info.magic_number) + ")";
            return info;
        }

        // 验证尺寸
        if (info.rows != 28 || info.cols != 28) {
            info.error_message = "Invalid image dimensions (expected 28x28, got " +
                                std::to_string(info.rows) + "x" + std::to_string(info.cols) + ")";
            return info;
        }

        // 计算预期文件大小：头部(4个int，每个4字节) + 图像数据
        std::size_t expected_size = 16 + info.item_count * info.rows * info.cols;

        if (info.file_size != expected_size) {
            info.error_message = "File size mismatch: expected " +
                                std::to_string(expected_size) + " bytes, got " +
                                std::to_string(info.file_size) + " bytes";
            return info;
        }

        info.is_valid = true;
        info.error_message = "OK";

    } catch (const std::exception& e) {
        info.error_message = std::string("Error reading file header: ") + e.what();
    }

    return info;
}

MNISTFileInfo MNISTLoader::read_label_file_header(const std::string& label_file) {
    MNISTFileInfo info;
    info.filename = label_file;
    info.exists = false;
    info.is_valid = false;
    info.rows = 0;  // 标签文件没有行列信息
    info.cols = 0;

    if (!FileUtils::file_exists(label_file)) {
        info.error_message = "File does not exist";
        return info;
    }

    info.exists = true;

    // 获取文件大小
    try {
        auto file_data = FileUtils::read_binary_file(label_file);
        info.file_size = file_data.size();
    } catch (...) {
        info.error_message = "Cannot read file size";
        return info;
    }

    // 打开文件读取头部信息
    std::ifstream file(label_file, std::ios::binary);
    if (!file.is_open()) {
        info.error_message = "Cannot open file for reading";
        return info;
    }

    try {
        // 读取魔数
        file.read(reinterpret_cast<char*>(&info.magic_number), sizeof(info.magic_number));
        info.magic_number = reverse_int(info.magic_number);

        // 读取项目数量
        file.read(reinterpret_cast<char*>(&info.item_count), sizeof(info.item_count));
        info.item_count = reverse_int(info.item_count);

        // 验证魔数
        if (info.magic_number != 2049) {
            info.error_message = "Invalid magic number for label file (expected 2049, got " +
                                std::to_string(info.magic_number) + ")";
            return info;
        }

        // 计算预期文件大小：头部(2个int，每个4字节) + 标签数据
        std::size_t expected_size = 8 + info.item_count;

        if (info.file_size != expected_size) {
            info.error_message = "File size mismatch: expected " +
                                std::to_string(expected_size) + " bytes, got " +
                                std::to_string(info.file_size) + " bytes";
            return info;
        }

        info.is_valid = true;
        info.error_message = "OK";

    } catch (const std::exception& e) {
        info.error_message = std::string("Error reading file header: ") + e.what();
    }

    return info;
}

MNISTFileInfo MNISTLoader::validate_image_file(const std::string& image_file) {
    return read_image_file_header(image_file);
}

MNISTFileInfo MNISTLoader::validate_label_file(const std::string& label_file) {
    return read_label_file_header(label_file);
}

bool MNISTLoader::validate_mnist_pair(const std::string& image_file,
                                     const std::string& label_file,
                                     std::string& error_msg) {

    // 验证图像文件
    auto image_info = validate_image_file(image_file);
    if (!image_info.is_valid) {
        error_msg = "Image file validation failed: " + image_info.error_message;
        return false;
    }

    // 验证标签文件
    auto label_info = validate_label_file(label_file);
    if (!label_info.is_valid) {
        error_msg = "Label file validation failed: " + label_info.error_message;
        return false;
    }

    // 检查图像和标签数量是否匹配
    if (image_info.item_count != label_info.item_count) {
        error_msg = "Image and label count mismatch: " +
                   std::to_string(image_info.item_count) + " images vs " +
                   std::to_string(label_info.item_count) + " labels";
        return false;
    }

    error_msg = "Validation successful: " +
                std::to_string(image_info.item_count) + " samples";
    return true;
}

void MNISTLoader::print_file_info(const MNISTFileInfo& info, std::ostream& os) {
    os << "\nFile: " << info.filename << std::endl;
    os << "  Exists: " << (info.exists ? "Yes" : "No") << std::endl;

    if (info.exists) {
        os << "  File size: " << info.file_size << " bytes" << std::endl;
        os << "  Magic number: " << info.magic_number;

        if (info.magic_number == 2051) {
            os << " (MNIST image file)" << std::endl;
        } else if (info.magic_number == 2049) {
            os << " (MNIST label file)" << std::endl;
        } else {
            os << " (UNKNOWN)" << std::endl;
        }

        os << "  Item count: " << info.item_count << std::endl;

        if (info.magic_number == 2051) {
            os << "  Image dimensions: " << info.rows << "x" << info.cols << std::endl;
        }

        os << "  Status: " << (info.is_valid ? "VALID" : "INVALID") << std::endl;

        if (!info.is_valid) {
            os << "  Error: " << info.error_message << std::endl;
        }
    }
}

bool MNISTLoader::check_data_directory(const std::string& data_dir) {
    std::cout << "\n=== Checking MNIST Data Directory ===" << std::endl;
    std::cout << "Directory: " << data_dir << std::endl;

    // 检查目录是否存在
    if (!FileUtils::file_exists(data_dir)) {
        std::cout << "✗ Data directory does not exist" << std::endl;
        return false;
    }

    std::cout << "✓ Data directory exists" << std::endl;

    // 定义需要检查的文件对
    struct FilePair {
        std::string image_file;
        std::string label_file;
        std::string description;
    };

    std::vector<FilePair> file_pairs = {
        {FileUtils::join_path(data_dir, "train-images-idx3-ubyte"),
         FileUtils::join_path(data_dir, "train-labels-idx1-ubyte"),
         "Training set"},

        {FileUtils::join_path(data_dir, "t10k-images-idx3-ubyte"),
         FileUtils::join_path(data_dir, "t10k-labels-idx1-ubyte"),
         "Test set"}
    };

    bool all_valid = true;

    for (const auto& pair : file_pairs) {
        std::cout << "\n" << pair.description << ":" << std::endl;

        // 验证图像文件
        auto image_info = validate_image_file(pair.image_file);
        print_file_info(image_info, std::cout);

        // 验证标签文件
        auto label_info = validate_label_file(pair.label_file);
        print_file_info(label_info, std::cout);

        // 验证配对
        std::string error_msg;
        if (validate_mnist_pair(pair.image_file, pair.label_file, error_msg)) {
            std::cout << "✓ Pair validation: " << error_msg << std::endl;
        } else {
            std::cout << "✗ Pair validation: " << error_msg << std::endl;
            all_valid = false;
        }
    }

    if (all_valid) {
        std::cout << "\n✓ All MNIST files are valid!" << std::endl;
    } else {
        std::cout << "\n✗ Some MNIST files have issues" << std::endl;
    }

    return all_valid;
}

MNISTData MNISTLoader::load(const std::string& image_file,
                           const std::string& label_file,
                           std::size_t max_samples) {
    MNISTData data;

    // 在加载前先验证文件
    std::string validation_error;
    if (!validate_mnist_pair(image_file, label_file, validation_error)) {
        std::cout << "Warning: File validation failed: " << validation_error << std::endl;
        std::cout << "Attempting to load anyway..." << std::endl;
    }

    // 打开图像文件
    std::ifstream image_stream(image_file, std::ios::binary);
    if (!image_stream.is_open()) {
        throw NeuralException("Cannot open MNIST image file: " + image_file);
    }

    // 读取图像文件头
    int magic_number = 0;
    image_stream.read(reinterpret_cast<char*>(&magic_number), sizeof(magic_number));
    magic_number = reverse_int(magic_number);

    int num_images = 0;
    image_stream.read(reinterpret_cast<char*>(&num_images), sizeof(num_images));
    num_images = reverse_int(num_images);

    int num_rows = 0;
    image_stream.read(reinterpret_cast<char*>(&num_rows), sizeof(num_rows));
    num_rows = reverse_int(num_rows);

    int num_cols = 0;
    image_stream.read(reinterpret_cast<char*>(&num_cols), sizeof(num_cols));
    num_cols = reverse_int(num_cols);

    // 限制样本数量
    // if (max_samples > 0 && max_samples < static_cast<std::size_t>(num_images)) {
    //     num_images = max_samples;
    // }

    // 打开标签文件
    std::ifstream label_stream(label_file, std::ios::binary);
    if (!label_stream.is_open()) {
        throw NeuralException("Cannot open MNIST label file: " + label_file);
    }

    // 读取标签文件头
    int label_magic_number = 0;
    label_stream.read(reinterpret_cast<char*>(&label_magic_number), sizeof(label_magic_number));
    label_magic_number = reverse_int(label_magic_number);

    int num_labels = 0;
    label_stream.read(reinterpret_cast<char*>(&num_labels), sizeof(num_labels));
    num_labels = reverse_int(num_labels);

    NEURAL_ASSERT(num_images == num_labels,
                  "Number of images and labels do not match");

    // 读取数据
    data.images.reserve(num_images);
    data.labels.reserve(num_images);

    std::vector<unsigned char> buffer(num_rows * num_cols);

    for (int i = 0; i < num_images; ++i) {
        // 读取图像
        image_stream.read(reinterpret_cast<char*>(buffer.data()), buffer.size());

        // 预处理并创建Tensor
        Tensor image = preprocess_image(buffer.data());
        data.images.push_back(std::move(image));

        // 读取标签
        unsigned char label = 0;
        label_stream.read(reinterpret_cast<char*>(&label), sizeof(label));
        data.labels.push_back(static_cast<int>(label));
    }

    data.count = data.images.size();
    return data;
}

Tensor MNISTLoader::preprocess_image(const unsigned char* raw_data) {
    // MNIST图像是28x28的灰度图
    Tensor image({1, 28, 28});  // [channels, height, width]

    // 归一化到[0, 1]
    for (int i = 0; i < 28; ++i) {
        for (int j = 0; j < 28; ++j) {
            image(0, i, j) = static_cast<DataType>(raw_data[i * 28 + j]) / 255.0f;
        }
    }

    return image;
}

MNISTData MNISTLoader::load_train(std::size_t max_samples) {
    std::string data_dir = "../../data";
    std::string train_images = FileUtils::join_path(data_dir, "train-images-idx3-ubyte");
    std::string train_labels = FileUtils::join_path(data_dir, "train-labels-idx1-ubyte");

    // 如果文件不存在，尝试下载
    if (!FileUtils::file_exists(train_images) || !FileUtils::file_exists(train_labels)) {
        download_if_needed(data_dir);
    }

    return load(train_images, train_labels, max_samples);
}

MNISTData MNISTLoader::load_test(std::size_t max_samples) {
    std::string data_dir = "../../data";
    std::string test_images = FileUtils::join_path(data_dir, "t10k-images-idx3-ubyte");
    std::string test_labels = FileUtils::join_path(data_dir, "t10k-labels-idx1-ubyte");

    // 如果文件不存在，尝试下载
    if (!FileUtils::file_exists(test_images) || !FileUtils::file_exists(test_labels)) {
        download_if_needed(data_dir);
    }

    return load(test_images, test_labels, max_samples);
}

Tensor MNISTLoader::images_to_batch(const std::vector<Tensor>& images) {
    if (images.empty()) {
        return Tensor();
    }
    
    // 假设所有图像形状相同
    std::size_t batch_size = images.size();
    Shape image_shape = images[0].shape();
    
    // 创建batch张量: [batch, channels, height, width]
    Shape batch_shape = {batch_size};
    batch_shape.insert(batch_shape.end(), image_shape.begin(), image_shape.end());
    
    Tensor batch(batch_shape);
    
    // 复制数据
    for (std::size_t b = 0; b < batch_size; ++b) {
        // 计算目标位置
        std::size_t offset = b * images[0].size();
        std::copy(images[b].data(), 
                  images[b].data() + images[b].size(),
                  batch.data() + offset);
    }
    
    return batch;
}

void MNISTLoader::display_image(const Tensor& image, std::ostream& os) {
    NEURAL_ASSERT(image.ndim() == 3 && image.shape()[0] == 1, 
                  "Image must be single channel 3D tensor");
    
    std::size_t height = image.shape()[1];
    std::size_t width = image.shape()[2];
    
    const char* grayscale = " .:-=+*#%@";
    const int levels = 10;
    
    for (std::size_t i = 0; i < height; ++i) {
        for (std::size_t j = 0; j < width; ++j) {
            DataType pixel = image(0, i, j);
            int level = static_cast<int>(pixel * (levels - 1));
            level = std::max(0, std::min(levels - 1, level));
            os << grayscale[level];
        }
        os << std::endl;
    }
}

// 简化版本：不实现实际下载，只检查文件是否存在
void MNISTLoader::download_if_needed(const std::string& data_dir) {
    // 创建数据目录
    if (!FileUtils::file_exists(data_dir)) {
        FileUtils::create_directory(data_dir);
    }
    
    // 检查必要的文件
    std::vector<std::string> required_files = {
        "train-images-idx3-ubyte",
        "train-labels-idx1-ubyte",
        "t10k-images-idx3-ubyte",
        "t10k-labels-idx1-ubyte"
    };
    
    bool all_exist = true;
    for (const auto& filename : required_files) {
        std::string path = FileUtils::join_path(data_dir, filename);
        if (!FileUtils::file_exists(path)) {
            all_exist = false;
            std::cerr << "Warning: MNIST file not found: " << path << std::endl;
            std::cerr << "Please download MNIST dataset from:" << std::endl;
            std::cerr << "http://yann.lecun.com/exdb/mnist/" << std::endl;
            std::cerr << "And place the files in the data/ directory." << std::endl;
        }
    }
    
    if (!all_exist) {
        throw NeuralException("MNIST dataset files not found. Please download them.");
    }
}

} // namespace neural
