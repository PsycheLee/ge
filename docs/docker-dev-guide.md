# Docker 开发环境使用指南

本文档说明如何使用 Docker 搭建 GE 项目的开发环境。

## 前置条件

1. 已安装 Docker 和 Docker Compose
2. 已下载 CANN Toolkit（可选，用于完整编译）

## 快速开始

### 方案一：仅基础开发环境（不含 CANN）

适用于代码开发、格式检查、部分 UT 测试。

```bash
# 构建镜像
docker-compose build

# 启动容器
docker-compose up -d

# 进入容器
docker exec -it ge-dev-env bash

# 在容器内检查环境
bash scripts/check_env.sh
```

### 方案二：完整开发环境（含 CANN）

适用于完整编译和运行。

#### 步骤 1：下载 CANN Toolkit

从[华为云下载](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/master/)对应版本的 CANN Toolkit：

```bash
# 示例：下载到项目根目录
wget https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/master/Ascend-cann-toolkit_xxx_linux-x86_64.run
```

#### 步骤 2：在容器内安装 CANN

```bash
# 启动容器
docker-compose up -d
docker exec -it ge-dev-env bash

# 在容器内安装 CANN（假设 .run 文件已挂载到 /workspace/ge）
bash Ascend-cann-toolkit_xxx_linux-x86_64.run --full --quiet --install-path=/usr/local/Ascend

# 配置环境变量
source /usr/local/Ascend/cann/set_env.sh

# 验证环境
bash scripts/check_env.sh
```

#### 步骤 3：构建项目

```bash
# 最小开发闭环
bash scripts/check_env.sh && source /usr/local/Ascend/cann/set_env.sh
bash build.sh --ge_compiler
bash tests/run_test.sh --ut=ge_common
```

## 常用操作

### 环境检查

```bash
docker exec -it ge-dev-env bash scripts/check_env.sh
```

### 构建项目

```bash
# 进入容器
docker exec -it ge-dev-env bash

# 构建所有子包
bash build.sh

# 构建单个子包
bash build.sh --ge_compiler
```

### 运行测试

```bash
# 运行 UT
docker exec -it ge-dev-env bash tests/run_test.sh --ut=ge_common

# 运行 ST
docker exec -it ge-dev-env bash tests/run_test.sh --st=ge
```

### 代码格式检查

```bash
docker exec -it ge-dev-env bash scripts/format_source_code.sh -c
```

## 持久化 CANN 安装

如果希望避免每次重建容器都重新安装 CANN，可以：

### 方法 1：挂载宿主机 CANN 目录

修改 `docker-compose.yml`：

```yaml
volumes:
  - .:/workspace/ge
  - /usr/local/Ascend:/usr/local/Ascend:ro  # 挂载宿主机 CANN
```

### 方法 2：创建包含 CANN 的自定义镜像

创建 `Dockerfile.full`：

```dockerfile
FROM ge-dev-env:latest

# 复制 CANN 安装包
COPY Ascend-cann-toolkit_xxx_linux-x86_64.run /tmp/

# 安装 CANN
RUN bash /tmp/Ascend-cann-toolkit_xxx_linux-x86_64.run --full --quiet --install-path=/usr/local/Ascend && \
    rm /tmp/Ascend-cann-toolkit_xxx_linux-x86_64.run

# 配置环境变量
RUN echo 'source /usr/local/Ascend/cann/set_env.sh' >> /etc/bash.bashrc
```

构建：

```bash
docker build -f Dockerfile.full -t ge-dev-full:latest .
```

## 访问昇腾硬件设备

如果宿主机有昇腾设备，需要：

1. 取消 `docker-compose.yml` 中 `devices` 和 `privileged` 的注释
2. 确保宿主机驱动已正确安装

## 故障排查

### 问题：环境检查失败

```bash
# 查看详细错误
docker exec -it ge-dev-env bash scripts/check_env.sh

# 检查 Python 依赖
docker exec -it ge-dev-env pip3 list
```

### 问题：CANN 环境未生效

```bash
# 手动 source 环境变量
docker exec -it ge-dev-env bash -c "source /usr/local/Ascend/cann/set_env.sh && env | grep ASCEND"
```

### 问题：构建失败

```bash
# 查看构建日志
docker exec -it ge-dev-env bash build.sh -h

# 清理构建产物
docker exec -it ge-dev-env rm -rf build_out/ build/ output/
```

## 清理

```bash
# 停止并删除容器
docker-compose down

# 删除镜像
docker rmi ge-dev-env:latest

# 清理构建缓存
docker system prune -a
```
