# GE Ubuntu 22.04 Dev Image

该目录提供一个用于编译 `ge` 项目的通用开发镜像，基础镜像为 `ubuntu:22.04`，默认用户为普通用户 `cann`。镜像内已配置国内软件源：

- `apt`：清华 Ubuntu 镜像，自动按架构选择 `ubuntu` 或 `ubuntu-ports`
- `pip`：清华 PyPI 镜像
- `npm`：淘宝镜像 `https://registry.npmmirror.com`

镜像内预装了 `build-essential`、`gcc/g++`、`cmake`、`ccache`、`python3`、`python3-dev`、`pip`、`nodejs`、`npm`、`clang-format`、`lcov`、`autoconf`、`automake`、`libtool`、`gperf`、`patch`、`libgraph-easy-perl` 等 `ge` 常用编译依赖。

## 构建镜像

在仓库根目录执行：

```bash
docker build -t ge-dev:ubuntu22.04 -f docker/dev/ubuntu22.04/Dockerfile .
```

如果希望容器内 `cann` 用户 UID/GID 与宿主机一致，可覆盖构建参数：

```bash
docker build \
  --build-arg USER_UID=$(id -u) \
  --build-arg USER_GID=$(id -g) \
  -t ge-dev:ubuntu22.04 \
  -f docker/dev/ubuntu22.04/Dockerfile .
```

## 启动容器

将当前仓库挂载到容器内的 `/workspace/ge`：

```bash
docker run --rm -it \
  -v "$(pwd)":/workspace/ge \
  --name ge-dev \
  ge-dev:ubuntu22.04
```

进入容器后可先执行：

```bash
bash scripts/check_env.sh
```

## 关于 CANN Toolkit

这个镜像不内置 `CANN Toolkit`，因此只提供 `ge` 的通用源码编译环境。若要完成 `ge` 的实际构建，你仍需在容器内额外挂载或安装 Toolkit，并在编译前手动执行类似命令：

```bash
source /usr/local/Ascend/cann/set_env.sh
```

如果 Toolkit 安装在其他路径，请改为对应的 `set_env.sh` 路径。
