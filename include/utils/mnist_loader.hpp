#ifndef NEURAL_MNIST_LOADER_HPP
#define NEURAL_MNIST_LOADER_HPP

#include "../core/tensor.hpp"
#include <vector>
#include <string>

namespace neural {

struct MNISTData {
    std::vector<Tensor> images;  // 每个Tensor形状: [1, 28, 28]
    std::vector<int> labels;     // 标签 0-9
    std::size_t count;
};


struct MNISTFileInfo {
    std::string filename;
    bool exists;
    std::size_t file_size;
    int magic_number;
    int item_count;
    int rows;
    int cols;
    bool is_valid;
    std::string error_message;
};

class MNISTLoader {
public:
    // 加载MNIST数据集
    static MNISTData load(const std::string& image_file, 
                          const std::string& label_file,
                          std::size_t max_samples = 0);
    
    // 加载训练集
    static MNISTData load_train(std::size_t max_samples = 0);
    
    // 加载测试集
    static MNISTData load_test(std::size_t max_samples = 0);
    
    // 预处理图像（归一化到[0, 1]）
    static Tensor preprocess_image(const unsigned char* raw_data);
    
    // 转换为batch Tensor
    static Tensor images_to_batch(const std::vector<Tensor>& images);
    
    // 显示图像（ASCII art）
    static void display_image(const Tensor& image, std::ostream& os = std::cout);
    
    // 下载MNIST数据集（如果不存在）
    static void download_if_needed(const std::string& data_dir = "data");

    // 验证MNIST文件
    static MNISTFileInfo validate_image_file(const std::string& image_file);
    static MNISTFileInfo validate_label_file(const std::string& label_file);

    // 验证一对图像和标签文件是否匹配
    static bool validate_mnist_pair(const std::string& image_file,
                                   const std::string& label_file,
                                   std::string& error_msg);

    // 显示文件信息
    static void print_file_info(const MNISTFileInfo& info, std::ostream& os = std::cout);

    // 检查数据目录中的所有MNIST文件
    static bool check_data_directory(const std::string& data_dir = "data");
    
private:
    static int reverse_int(int i);
    static std::string get_mnist_url(const std::string& filename);
    static std::string get_mnist_filename(const std::string& filename);

    static MNISTFileInfo read_image_file_header(const std::string& image_file);
    static MNISTFileInfo read_label_file_header(const std::string& label_file);
};

} // namespace neural

#endif // NEURAL_MNIST_LOADER_HPP
