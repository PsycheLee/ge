#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set -euo pipefail # 命令执行错误则退出

# ---------- 函数定义 ----------
usage() {
    cat <<EOF
Usage: $0 [OPTIONS]

选项:
  -t, --target TARGET      指定要构建和运行的目标 (sample_and_run_python)
  -d, --devices DEVICE_IDS 指定设备ID列表，用逗号分隔 (例如: 0,1 或 0,4)
  -h, --help               显示此帮助信息

默认行为:
  当未指定目标时，默认构建、dump图并在多卡上运行
  默认设备ID为 0,1
EOF
    exit 0
}

# 默认目标
TARGET="sample_and_run_python"
# 默认设备ID（多卡场景）
DEVICE_IDS="0,1"

# ---------- 解析命令行参数 ----------
while [[ $# -gt 0 ]]; do
    case "$1" in
        -t|--target)
            TARGET="$2"
            shift 2
            ;;
        -d|--devices)
            DEVICE_IDS="$2"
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
echo "[Info] 测试用例设置为: tp"

set +u
if [[ -z "${ASCEND_HOME_PATH}" ]]; then
  echo -e "ERROR 环境变量ASCEND_HOME_PATH 未配置" >&2
  echo -e "ERROR 请先执行: source /usr/local/Ascend/cann/set_env.sh  " >&2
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

ASCEND_LIB_DIR="${ASCEND_HOME_PATH}/lib64"
echo "[Info] ASCEND_LIB_DIR = ${ASCEND_LIB_DIR}"

# ----------  生成 build 目录 ----------
BUILD_DIR="build"
if [[ ! -d "${BUILD_DIR}" ]]; then
  echo "[Info] 创建构建目录 ${BUILD_DIR}"
  mkdir -p "${BUILD_DIR}"
fi

# ----------  设置 LD_LIBRARY_PATH ----------
export LD_LIBRARY_PATH="${ASCEND_LIB_DIR}:${LD_LIBRARY_PATH:-}"
echo "[Info] LD_LIBRARY_PATH 已设置为: ${LD_LIBRARY_PATH}"

# ----------  运行 python 图构建代码 ----------
dump_and_run_python_graph(){
  echo "[Info] 开始运行 Python 图构建代码"
  SHOWCASE_DIR="src"
  INSTALL_LIB_DIR="build/whl_package"
  TMP_ES_PYTHON_PATH=""
  if [[ -d "${INSTALL_LIB_DIR}" ]]; then
      TMP_ES_PYTHON_PATH=$PWD/${INSTALL_LIB_DIR}
      echo "[Info] TMP_ES_PYTHON_PATH = ${TMP_ES_PYTHON_PATH}"
  fi
  if [[ -n "${TMP_ES_PYTHON_PATH}" ]]; then
      export PYTHONPATH="${TMP_ES_PYTHON_PATH}:${PYTHONPATH:-}"
      echo "[Info] PYTHONPATH = ${PYTHONPATH}"
  else
      echo "[Warning] 未找到有效的临时生成的Es Python模块路径"
  fi
  echo "[Info] LD_LIBRARY_PATH = ${LD_LIBRARY_PATH}"
  if [[ ! -d "${SHOWCASE_DIR}" ]]; then
      echo "[Warning] 展示的目录不存在 ${SHOWCASE_DIR}"
      return 0
  fi

  # 解析设备ID列表
  IFS=',' read -ra DEVICE_ID_ARRAY <<< "${DEVICE_IDS}"
  DEVICE_COUNT=${#DEVICE_ID_ARRAY[@]}

  echo "[Info] 设备列表: ${DEVICE_IDS}"
  echo "[Info] 设备数量: ${DEVICE_COUNT}"
  echo "[Info] 确保您有 ${DEVICE_COUNT} 个可用的NPU设备"

  # 配置多卡运行环境变量
  export ASCEND_SLOG_PRINT_TO_STDOUT=1
  export ASCEND_GLOBAL_LOG_LEVEL=3
  export DUMP_GE_GRAPH=2
  export DUMP_GRAPH_LEVEL=2
  export DUMP_GRAPH_PATH="./"

  # 配置rank table json文件路径
  CURR_DIR=$(pwd)
  export RANK_TABLE_FILE="${CURR_DIR}/rank_table/rank_table_2p.json"

  if [ ! -f "$RANK_TABLE_FILE" ]; then
    echo "[Error] rank_table_2p.json 不存在: $RANK_TABLE_FILE"
    echo "[Hint] 如果使用其他设备组合，请确保有对应的 rank_table 文件"
    return 1
  fi

  echo "[Info] Using rank table: $RANK_TABLE_FILE"

  # 创建日志目录
  LOG_DIR="logs"
  mkdir -p "${LOG_DIR}"

  # 生成时间戳用于日志文件
  TIMESTAMP=$(date +%Y%m%d_%H%M%S)

  # 初始化进程数组和设备映射
  PIDS=()
  declare -A DEVICE_ID_MAP

  echo "[Info] 开始运行多卡并行任务..."
  RANK_INDEX=0
  for DEVICE_ID in "${DEVICE_ID_ARRAY[@]}"; do
    # 清理设备ID (移除可能的前导/尾随空格)
    CLEANED_DEVICE_ID=$(echo "${DEVICE_ID}" | tr -d '[:space:]')

    # 为每个设备创建单独的日志文件
    LOG_FILE="${LOG_DIR}/python_deviceid_${CLEANED_DEVICE_ID}_timestamp_${TIMESTAMP}.log"

    echo "[Info] 在设备 ${CLEANED_DEVICE_ID} 上运行 Python sample (RANK_ID=${RANK_INDEX}, 日志: ${LOG_FILE})"

    # 为每个进程设置 RANK_ID 环境变量并运行
    RANK_ID=${RANK_INDEX} python3 src/make_pfa_hcom_graph.py "${CLEANED_DEVICE_ID}" > "${LOG_FILE}" 2>&1 &

    # 保存进程ID和对应的设备ID
    CURRENT_PID=$!
    PIDS+=("$CURRENT_PID")
    DEVICE_ID_MAP["$CURRENT_PID"]="$CLEANED_DEVICE_ID"

    # rank_id 递增
    RANK_INDEX=$((RANK_INDEX + 1))
  done

  echo "[Info] 等待所有设备任务完成..."
  ALL_SUCCESS=true
  for PID in "${PIDS[@]}"; do
    echo "[Info] wait 子进程 ${PID} ..." >&2
    wait "${PID}"
    STATUS=$?

    # 从映射中获取对应的设备ID
    ASSOCIATED_DEVICE_ID=${DEVICE_ID_MAP["$PID"]}

    if [[ ${STATUS} -eq 0 ]]; then
      echo "[Info] 进程 ${PID} (设备ID: ${ASSOCIATED_DEVICE_ID}) 成功完成" >&2
    else
      echo "[Warning] 进程 ${PID} (设备ID: ${ASSOCIATED_DEVICE_ID}) 以非零状态退出: ${STATUS}" >&2
      ALL_SUCCESS=false
    fi
  done

  echo "" >&2
  echo "========================================" >&2
  echo "[Info] 所有设备任务处理完毕" >&2
  echo "========================================" >&2

  if [ "$ALL_SUCCESS" = true ]; then
    return 0
  else
    return 1
  fi
}

case "${TARGET}" in
  sample_and_run_python)
    echo "[Info] 开始清理构建目录并准备重编译"
    rm -rf "${BUILD_DIR}"
    echo "[Info] 创建构建目录 ${BUILD_DIR}"
    mkdir -p "${BUILD_DIR}"
    echo "[Info] 开始CMake构建"
    cmake -S . -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
    echo "[Info] 开始构建ES库"
    cmake --build "${BUILD_DIR}" --target build_es_all -j"$(nproc)"
    echo "[Info] 安装ES库"
    pip install --force-reinstall --upgrade --target ./${BUILD_DIR}/whl_package  "./${BUILD_DIR}/output/whl/es_all-1.0.0-py3-none-any.whl"
    export LD_LIBRARY_PATH="$PWD/${BUILD_DIR}/output/lib64:$LD_LIBRARY_PATH"

    if dump_and_run_python_graph; then
      echo ""
      echo "========================================"
      echo "[Success] sample_and_run_python 执行成功！"
      echo "========================================"
      echo "[Info] TP多卡并行执行完成"
      echo "[Info] pbtxt图文件已生成在当前目录 (以 ge_onnx_ 开头)"
      echo "[Info] data输出文件已生成在当前目录 (PfaHcomTP_*.data)"
      echo "[Info] 日志文件已保存到 logs/ 目录"
      echo "[Info] dump文件夹: pid_*_deviceid_* (可选，用于调试)"
      echo "========================================"
    else
      echo ""
      echo "========================================"
      echo "[Error] sample_and_run_python 执行失败！"
      echo "========================================"
      echo "[Error] 请检查日志: logs/"
      echo "========================================"
      exit 1
    fi
    ;;
  *)
    echo "错误: 未知目标 ${TARGET}" >&2
    exit 1
    ;;
esac
