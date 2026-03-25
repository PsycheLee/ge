# GE (Graph Engine) 开发环境 Dockerfile
# 分阶段构建，提高成功率

FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=Asia/Shanghai

WORKDIR /workspace/ge

# 阶段1：安装核心编译工具（最重要）
RUN apt-get -o Acquire::Retries=8 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 update && apt-get install -y --fix-missing --no-install-recommends \
    gcc-9 g++-9 \
    build-essential \
    cmake \
    make \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# 阶段2：安装构建工具
RUN apt-get -o Acquire::Retries=8 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 update && apt-get install -y --fix-missing --no-install-recommends \
    ccache \
    autoconf \
    automake \
    libtool \
    gperf \
    patch \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# 阶段3：安装 Python 环境
RUN apt-get -o Acquire::Retries=8 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 update && apt-get install -y --fix-missing --no-install-recommends \
    python3.10 \
    python3-pip \
    python3.10-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# 阶段4：安装测试和版本控制工具
RUN apt-get -o Acquire::Retries=8 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 update && apt-get install -y --fix-missing --no-install-recommends \
    lcov \
    libasan6 \
    git \
    wget \
    curl \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# 阶段5：安装可选工具（可以失败）
RUN apt-get -o Acquire::Retries=8 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 update && apt-get install -y --fix-missing --no-install-recommends \
    vim \
    libgraph-easy-perl \
    graphviz \
    || true \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# 设置 GCC 9 为默认版本
RUN update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-9 90 \
    --slave /usr/bin/g++ g++ /usr/bin/g++-9 \
    --slave /usr/bin/gcov gcov /usr/bin/gcov-9

# 修复 libtool 问题
RUN ln -sf /usr/bin/libtoolize /usr/bin/libtool

# 安装 Python 依赖
COPY requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --upgrade pip && \
    pip3 install -r /tmp/requirements.txt && \
    rm /tmp/requirements.txt

ENV PATH="/usr/local/bin:${PATH}"
ENV ASCEND_HOME_PATH=/usr/local/Ascend

RUN mkdir -p /usr/local/Ascend

COPY . /workspace/ge/

SHELL ["/bin/bash", "-c"]
CMD ["/bin/bash"]
