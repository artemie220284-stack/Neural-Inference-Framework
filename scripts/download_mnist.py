#!/usr/bin/env python3
"""
MNIST数据集下载脚本
下载MNIST数据集到 data/ 目录
"""

import os
import gzip
import struct
import numpy as np
import urllib.request
from tqdm import tqdm

# MNIST数据集URL
MNIST_URLS = {
    'train_images': 'http://yann.lecun.com/exdb/mnist/train-images-idx3-ubyte.gz',
    'train_labels': 'http://yann.lecun.com/exdb/mnist/train-labels-idx1-ubyte.gz',
    'test_images': 'http://yann.lecun.com/exdb/mnist/t10k-images-idx3-ubyte.gz',
    'test_labels': 'http://yann.lecun.com/exdb/mnist/t10k-labels-idx1-ubyte.gz'
}

# 本地文件名
MNIST_FILES = {
    'train_images': 'train-images-idx3-ubyte',
    'train_labels': 'train-labels-idx1-ubyte',
    'test_images': 't10k-images-idx3-ubyte',
    'test_labels': 't10k-labels-idx1-ubyte'
}

def download_file(url, filename, data_dir='data'):
    """下载文件并显示进度条"""
    os.makedirs(data_dir, exist_ok=True)
    filepath = os.path.join(data_dir, filename)
    
    if os.path.exists(filepath):
        print(f"文件已存在: {filepath}")
        return True
    
    print(f"下载: {filename}")
    try:
        # 使用urllib下载
        req = urllib.request.urlopen(url)
        file_size = int(req.headers.get('Content-Length', 0))
        
        # 下载数据
        chunk_size = 8192
        downloaded = 0
        
        with open(filepath + '.gz', 'wb') as f:
            with tqdm(total=file_size, unit='B', unit_scale=True, desc=filename) as pbar:
                while True:
                    chunk = req.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    pbar.update(len(chunk))
        
        # 解压.gz文件
        print(f"解压: {filename}.gz")
        with gzip.open(filepath + '.gz', 'rb') as f_in:
            with open(filepath, 'wb') as f_out:
                f_out.write(f_in.read())
        
        # 删除.gz文件
        os.remove(filepath + '.gz')
        print(f"完成: {filename}")
        return True
        
    except Exception as e:
        print(f"下载失败 {filename}: {e}")
        # 清理可能的部分文件
        if os.path.exists(filepath + '.gz'):
            os.remove(filepath + '.gz')
        if os.path.exists(filepath):
            os.remove(filepath)
        return False

def verify_mnist_files(data_dir='data'):
    """验证MNIST文件是否正确"""
    print("\n验证MNIST文件...")
    
    for key, filename in MNIST_FILES.items():
        filepath = os.path.join(data_dir, filename)
        
        if not os.path.exists(filepath):
            print(f"  缺失: {filename}")
            return False
        
        # 检查文件大小
        file_size = os.path.getsize(filepath)
        
        # 粗略检查（不解析完整内容）
        if 'images' in key:
            if file_size < 10000000:  # 图像文件应该大于10MB
                print(f"  文件过小: {filename} ({file_size} bytes)")
                return False
        else:
            if file_size < 10000:  # 标签文件应该大于10KB
                print(f"  文件过小: {filename} ({file_size} bytes)")
                return False
        
        print(f"  ✓ {filename} ({file_size:,} bytes)")
    
    print("所有MNIST文件验证通过！")
    return True

def main():
    """主函数"""
    print("=" * 60)
    print("MNIST数据集下载工具")
    print("=" * 60)
    
    # 检查data目录
    data_dir = 'data'
    os.makedirs(data_dir, exist_ok=True)
    
    # 下载所有文件
    success = True
    for key, url in MNIST_URLS.items():
        filename = MNIST_FILES[key]
        if not download_file(url, filename, data_dir):
            success = False
    
    if success:
        # 验证文件
        if verify_mnist_files(data_dir):
            print("\n" + "=" * 60)
            print("MNIST数据集准备完成！")
            print(f"数据保存在: {os.path.abspath(data_dir)}/")
            print("=" * 60)
        else:
            print("\n错误: 文件验证失败，请重新下载")
    else:
        print("\n错误: 部分文件下载失败")

if __name__ == '__main__':
    main()
