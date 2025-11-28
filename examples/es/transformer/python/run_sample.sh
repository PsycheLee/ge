#!/usr/bin/env bash
#
# 作用：检测 .dev_env → 生成 build → 在指定目标执行前清理旧产物 → CMake 构建 → 设置 LD_LIBRARY_PATH → 运行指定目标
#
# 选项：
#   -t, --target [sample|sample_and_run|sample_and_run_python]  指定要构建和运行的目标（默认: sample）
#   -h, --help                                    显示帮助信息
#

set -euo pipefail # 命令执行错误则退出

# ---------- 函数定义 ----------
usage() {
    cat <<EOF
Usage: $0 [OPTIONS]

选项:
  -t, --target TARGET   指定要构建和运行的目标 (sample 或 sample_and_run 或 sample_and_run_python)
  -h, --help            显示此帮助信息

默认行为:
  当未指定目标时，默认构建并dump图
EOF
    exit 0
}

# 默认目标
TARGET="sample"
# 默认测试用例
CASE_NAME="transformer"

# ---------- 解析命令行参数 ----------
while [[ $# -gt 0 ]]; do
    case "$1" in
        -t|--target)
            TARGET="$2"
            shift 2
            ;;
        -h|--help)
            usage
            ;;
        *)
            echo "未知选项: $1" >&2
            usage
            exit 1
            ;;
    esac
done

# 验证目标有效性
VALID_TARGETS=("sample_and_run_python")
if [[ ! " ${VALID_TARGETS[@]} " =~ " ${TARGET} " ]]; then
    echo "错误: 无效目标 '${TARGET}'。有效目标: ${VALID_TARGETS[*]}" >&2
    exit 1
fi

echo "[Info] 目标设置为: ${TARGET}"
echo "[Info] 测试用例设置为: ${CASE_NAME}"

# ---------- 1. 检查 .dev_env ----------
if [[ ! -f ".dev_env" ]]; then
  echo "ERROR: 找不到 .dev_env，请先执行 ./prepare_dev_env.sh 准备编译环境！" >&2
  exit 1
fi

# ---------- 2. 解析 .dev_env ----------
# 仅接受 KEY=VALUE，无空格、无注释
declare -A DEV_VARS
while IFS='=' read -r key value; do
  # 跳过空行及注释
  [[ -z "${key// /}" || "${key:0:1}" == "#" ]] && continue
  DEV_VARS["$key"]="$value"
done < .dev_env

# 必要变量检查
ASCEND_INSTALL_PATH=${DEV_VARS[ASCEND_INSTALL_PATH]:-}
if [[ -z "${ASCEND_INSTALL_PATH}" ]]; then
  echo "ERROR: .dev_env 中缺少 ASCEND_INSTALL_PATH 变量" >&2
  exit 1
fi

# ---------- 自动获取系统架构 ----------
ARCH=$(uname -m)
OS=$(uname -s | tr '[:upper:]' '[:lower:]')

# 映射架构名称
case "${ARCH}" in
  x86_64|amd64)
    ASCEND_ARCH="x86_64-linux"
    ;;
  aarch64|arm64)
    ASCEND_ARCH="aarch64-linux"
    ;;
  *)
    echo "WARNING: 未识别的架构 ${ARCH}，使用默认值 x86_64-linux" >&2
    ASCEND_ARCH="x86_64-linux"
    ;;
esac

echo "[Info] 检测到系统架构: ${ARCH}"
echo "[Info] 使用 ASCEND 架构: ${ASCEND_ARCH}"

ASCEND_LIB_DIR="${ASCEND_INSTALL_PATH}/latest/lib64"
echo "[Info] ASCEND_LIB_DIR = ${ASCEND_LIB_DIR}"

# 预先设置 LD_LIBRARY_PATH，保证 gen_esb 能加载
export LD_LIBRARY_PATH="${ASCEND_LIB_DIR}:${LD_LIBRARY_PATH:-}"
echo "[Info] 预先设置 LD_LIBRARY_PATH=${LD_LIBRARY_PATH} 以支持 gen_esb 运行"

# ---------- 3. 生成 build 目录 ----------
BUILD_DIR="build"
if [[ ! -d "${BUILD_DIR}" ]]; then
  echo "[Info] 创建构建目录 ${BUILD_DIR}"
  mkdir -p "${BUILD_DIR}"
fi

# ---------- 5. 设置 LD_LIBRARY_PATH ----------
export LD_LIBRARY_PATH="${ASCEND_LIB_DIR}:${LD_LIBRARY_PATH:-}"
echo "[Info] LD_LIBRARY_PATH 已设置为: ${LD_LIBRARY_PATH}"
# ---------- 6. 运行 python 图构建代码 ----------

run_python_graphs(){
  echo "[Info] 开始运行 Python 图构建代码"
  ASCEND_PYTHON_PATH="${ASCEND_INSTALL_PATH}/latest/compiler/python/site-packages"
  SHOWCASE_DIR="src"
  GENERATED_DIR="build/es_all_build/python_package"
  PYTHONPATH_PATHS=""
  if [[ -d "${ASCEND_PYTHON_PATH}" ]]; then
      PYTHONPATH_PATHS="${ASCEND_PYTHON_PATH}"
  else
      echo "[Warning] 未找到 Ascend Python 模块路径：${ASCEND_PYTHON_PATH}"
  fi
  if [[ -d "${GENERATED_DIR}" ]]; then
      PYTHONPATH_PATHS="${PYTHONPATH_PATHS:+$PYTHONPATH_PATHS:}${GENERATED_DIR}"
      echo "[Info] PYTHONPATH = ${PYTHONPATH}"
  fi
  if [[ -n "${PYTHONPATH_PATHS}" ]]; then
      export PYTHONPATH="${PYTHONPATH_PATHS}:${PYTHONPATH:-}"
      echo "[Info] PYTHONPATH = ${PYTHONPATH}"
  else
      echo "[Warning] 未找到有效的 Python 模块路径"
  fi

  if [[ ! -d "${SHOWCASE_DIR}" ]]; then
      echo "[Warning] 展示的目录不存在 ${SHOWCASE_DIR}"
      return 0
  fi

  python_files=()
  while IFS= read -r -d '' file; do
    python_files+=("$file")
  done < <(find  "${SHOWCASE_DIR}" -name "*.py" -print0)

  if [[ ${#python_files[@]} -eq 0 ]]; then
    echo "[Warning] 在 ${SHOWCASE_DIR} 未找到 Python 文件"
    return 0
  fi

  for py_file in "${python_files[@]}"; do
    echo "[Info] 运行：${py_file} "
    if python3 "${py_file}" || true; then
      if [[ ${PIPESTATUS[0]} -eq 0 ]]; then
        echo "[Success] ${py_file} 执行成功"
      else
        echo "[Error] ${py_file} 执行失败（退出码：${PIPESTATUS[0]} ）"
      fi
    fi
  done
  return 0
}

case "${TARGET}" in
  sample_and_run_python)
    echo "[Info] 开始准备并编译"
    mkdir -p "${BUILD_DIR}"
    cmake -S . -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
    cmake --build "${BUILD_DIR}" -j"$(nproc)"
    echo "[Info] 开始准备并编译目标: sample_and_run_python"
    run_python_graphs
    echo "[Success] sample_and_run_python 执行成功，pbtxt和data输出dump 已生成在当前目录"
    ;;
  *)
    echo "错误: 未知目标 ${TARGET}" >&2
    exit 1
    ;;
esac