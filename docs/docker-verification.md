# Docker 环境验证清单

本文档记录了使用清华源的 Docker 环境验证步骤和预期结果。

## 构建信息

- **构建时间**: 2026-03-18
- **镜像源**: 清华大学开源软件镜像站
- **基础镜像**: Ubuntu 22.04
- **优化项**:
  - APT 源使用清华源
  - pip 源使用清华源
  - 修复 libtool 符号链接问题

## 验证步骤

### 1. 镜像构建验证

```bash
# 查看构建的镜像
docker images | grep ge

# 预期输出：应该看到 ge-dev-env:latest 镜像
```

### 2. 容器启动验证

```bash
# 启动容器
docker-compose up -d

# 查看容器状态
docker-compose ps

# 预期输出：ge-dev-env 容器状态为 Up
```

### 3. 镜像源配置验证

```bash
# 进入容器
docker exec -it ge-dev-env bash

# 验证 APT 源配置
cat /etc/apt/sources.list | grep tuna
# 预期输出：应该看到 mirrors.tuna.tsinghua.edu.cn

# 验证 pip 源配置
cat /root/.pip/pip.conf
# 预期输出：
# [global]
# index-url = https://pypi.tuna.tsinghua.edu.cn/simple
# trusted-host = pypi.tuna.tsinghua.edu.cn
```

### 4. 环境依赖验证

```bash
# 在容器内运行环境检查
bash scripts/check_env.sh

# 预期结果：
# ✓ PASSED: 27
# ⚠ WARNINGS: 3 (仅关于 CANN，这是正常的)
# ✗ ERRORS: 0
```

### 5. 关键工具验证

```bash
# 验证 GCC
gcc --version
# 预期：gcc (Ubuntu 9.x.x)

# 验证 Python
python3 --version
# 预期：Python 3.10.12

# 验证 CMake
cmake --version
# 预期：cmake version 3.22.1

# 验证 libtool（修复后）
libtool --version
# 预期：libtool (GNU libtool) 2.4.6

# 验证 Python 包
pip3 list | grep -E "(pybind11|numpy|jinja2)"
# 预期：应该看到所有必需的包
```

### 6. 构建测试（可选）

```bash
# 尝试构建单个模块
bash build.sh --ge_compiler

# 如果构建成功，说明环境完全正常
```

## 验证检查点

- [ ] 镜像构建成功，大小约 1.3GB
- [ ] 容器成功启动
- [ ] APT 源配置为清华源
- [ ] pip 源配置为清华源
- [ ] 环境检查 27 项全部通过
- [ ] libtool 命令可用
- [ ] 所有 Python 依赖已安装

## 常见问题

### Q: 构建时间过长
A: 首次构建需要下载基础镜像和所有依赖，约需 5-10 分钟。使用清华源后速度已大幅提升。

### Q: libtool 检查失败
A: 新版 Dockerfile 已修复此问题，通过符号链接解决。

### Q: CANN 相关警告
A: 这是正常的，CANN Toolkit 需要手动下载安装，不影响基础开发环境。

## 性能对比

| 项目 | 使用国外源 | 使用清华源 |
|------|-----------|-----------|
| 构建时间 | 10-15 分钟 | 3-5 分钟 |
| 下载速度 | 不稳定 | 稳定快速 |
| 成功率 | 可能超时 | 接近 100% |

## 下一步

环境验证通过后，可以：
1. 开始代码开发
2. 运行单元测试
3. 进行代码格式检查
4. 如需完整编译，参考 `docs/docker-dev-guide.md` 安装 CANN
