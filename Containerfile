FROM ubuntu:24.04

# 设置环境变量
ENV DEBIAN_FRONTEND=noninteractive
ENV WORKSPACE=/workspace
ENV PIPX_HOME=/opt/pipx
ENV PIPX_BIN_DIR=/usr/local/bin
ENV PATH="${PIPX_BIN_DIR}:${PATH}"

# 更新系统并安装基础工具
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    ninja-build \
    clang \
    clang-format \
    clang-tidy \
    cppcheck \
    gdb \
    lldb \
    valgrind \
    git \
    python3 \
    python3-pip \
    python3-venv \
    python3-dev \
    pipx \
   libglfw3-dev \
    libgl1-mesa-dev \
    libx11-dev \
    libxi-dev \
    libxrandr-dev \
    libxinerama-dev \
    libxcursor-dev \
    libopengl0 \
    libegl1-mesa-dev \
    libgles2-mesa-dev \
    wget \
    curl \
    sudo \
    vim \
    htop \
    openssh-server \
   && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# 初始化 pipx（非常重要！）
RUN pipx ensurepath && \
    pipx completions



# 设置工作目录
WORKDIR ${WORKSPACE}


