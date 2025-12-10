FROM ubuntu:24.04

# 设置环境变量
ENV DEBIAN_FRONTEND=noninteractive
ENV WORKSPACE=/workspace
ENV PIPX_HOME=/opt/pipx
ENV PIPX_BIN_DIR=/usr/local/bin
ENV PATH="${PIPX_BIN_DIR}:${PATH}"

# 更新系统并安装基础工具
RUN apt-get update && apt-get install -y \
    # C++ 开发工具链
    build-essential \
    cmake \
    ninja-build \
    clang \
    clang-format \
    clang-tidy \
    cppcheck \
    # 调试工具
    gdb \
    lldb \
    valgrind \
    # 版本控制
    git \
    # Python 环境
    python3 \
    python3-pip \
    python3-venv \
    python3-dev \
    # pipx（关键！）
    pipx \
    # 其他必要工具
    wget \
    curl \
    sudo \
    vim \
    htop \
    openssh-server \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# 初始化 pipx（非常重要！）
RUN pipx ensurepath && \
    pipx completions



# 设置工作目录
WORKDIR ${WORKSPACE}


