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
#
# 选项：
#   -t, --target [sample|sample_and_run]  指定要构建和运行的目标（默认: sample）
#   -h, --help                                    显示帮助信息
#
# 说明：
#   sample_and_run: 编译并在NPU设备0,1上运行TP图（固定使用这两个设备）
#
# 注意：
#   本示例固定使用设备0和设备1，这两个设备ID必须与 rank_table/rank_table_2p.json
#   配置文件中的设备ID匹配。如需使用其他设备，请手动修改 rank_table_2p.json 文件。


set -euo pipefail # 命令执行错误则退出

# ---------- 函数定义 ----------
usage() {
    cat <<EOF
Usage: $0 [OPTIONS]

选项:
  -t, --target TARGET      指定要构建和运行的目标 (sample 或 sample_and_run)
  -h, --help               显示此帮助信息

默认行为:
  当未指定目标时，默认构建并dump图

注意:
  sample_and_run 目标固定使用NPU设备0和1，这与 rank_table/rank_table_2p.json 配置对应
  如需使用其他设备(如2,3或4,5)，请手动修改 rank_table_2p.json 文件中的 device_id 和 device_ip
EOF
    exit 0
}

# 默认目标
TARGET="sample"
# 默认测试用例
CASE_NAME="tp"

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
VALID_TARGETS=("sample" "sample_and_run")
if [[ ! " ${VALID_TARGETS[@]} " =~ " ${TARGET} " ]]; then
    echo "错误: 无效目标 '${TARGET}'。有效目标: ${VALID_TARGETS[*]}" >&2
    exit 1
fi

echo "[Info] 目标设置为: ${TARGET}"
echo "[Info] 测试用例设置为: ${CASE_NAME}"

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
# ---------- 6. 运行指定目标 ----------
case "${TARGET}" in
  sample)
    echo "[Info] 开始准备并编译目标: sample"
    echo "[Info] 重新生成 CMake 构建文件并开始编译 sample"
    mkdir -p "${BUILD_DIR}"

    cmake -S . -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
    cmake --build "${BUILD_DIR}" --target sample -j"$(nproc)"
    
    echo "[Info] 运行 ${BUILD_DIR}/sample dump ${CASE_NAME}"
    if [[ -x "${BUILD_DIR}/sample" ]]; then
      "${BUILD_DIR}/sample" dump ${CASE_NAME}
      echo "[Success] sample 执行成功，TP图的pbtxt dump 已生成在当前目录。该文件以 ge_onnx_ 开头，可以在 netron 中打开显示"
    else
      echo "ERROR: 找不到或不可执行 ${BUILD_DIR}/sample" >&2
      exit 1
    fi
    ;;
  sample_and_run)
    echo "[Info] 开始准备并编译目标: sample_and_run (Multi-Device TP)"
    echo "[Info] 固定使用设备0和设备1 (与 rank_table_2p.json 配置对应)"

    # 先编译 sample
    bash "$0" -t sample

    echo "[Info] 设置NPU设备下的环境变量 ${ASCEND_HOME_PATH}/set_env.sh"
    echo "[Info] 检查环境变量和文件"
    if [ -z "${ASCEND_HOME_PATH:-}" ]; then
      echo "[Error] ASCEND_HOME_PATH 未设置"
      exit 1
    fi

    SETENV_FILE="${ASCEND_HOME_PATH}/set_env.sh"
    if [ ! -f "$SETENV_FILE" ]; then
      echo "[Error] set_env.sh 不存在: $SETENV_FILE"
      exit 1
    fi
    # 临时禁用错误退出进行 source
    set +e
    source "$SETENV_FILE"
    set -e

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
      echo "[Hint] 请确认 rank_table 文件存在且配置正确"
      exit 1
    fi

    echo "[Info] Using rank table: $RANK_TABLE_FILE"

    # 创建日志目录
    LOG_DIR="logs"
    mkdir -p "${LOG_DIR}"

    # 生成时间戳用于日志文件
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)

    echo "[Info] 开始运行 sample_and_run..."

    # 在设备0上运行 (RANK_ID=0)
    LOG_FILE_DEV0="${LOG_DIR}/sample_device0_timestamp_${TIMESTAMP}.log"
    echo "[Info] 在设备0上运行 sample (RANK_ID=0, 日志: ${LOG_FILE_DEV0})"
    RANK_ID=0 DEVICE_ID=0 "${BUILD_DIR}/sample" run > "${LOG_FILE_DEV0}" 2>&1 &
    PID_DEV0=$!

    # 在设备1上运行 (RANK_ID=1)
    LOG_FILE_DEV1="${LOG_DIR}/sample_device1_timestamp_${TIMESTAMP}.log"
    echo "[Info] 在设备1上运行 sample (RANK_ID=1, 日志: ${LOG_FILE_DEV1})"
    RANK_ID=1 DEVICE_ID=1 "${BUILD_DIR}/sample" run > "${LOG_FILE_DEV1}" 2>&1 &
    PID_DEV1=$!

    echo "[Info] 等待所有设备任务完成..."
    ALL_SUCCESS=true

    # 等待设备0进程
    echo "[Info] 等待设备0进程 ${PID_DEV0} ..." >&2
    wait "${PID_DEV0}"
    STATUS_DEV0=$?
    if [[ ${STATUS_DEV0} -eq 0 ]]; then
      echo "[Info] 进程 ${PID_DEV0} (设备0) 成功完成" >&2
    else
      echo "[Warning] 进程 ${PID_DEV0} (设备0) 以非零状态退出: ${STATUS_DEV0}" >&2
      ALL_SUCCESS=false
    fi

    # 等待设备1进程
    echo "[Info] 等待设备1进程 ${PID_DEV1} ..." >&2
    wait "${PID_DEV1}"
    STATUS_DEV1=$?
    if [[ ${STATUS_DEV1} -eq 0 ]]; then
      echo "[Info] 进程 ${PID_DEV1} (设备1) 成功完成" >&2
    else
      echo "[Warning] 进程 ${PID_DEV1} (设备1) 以非零状态退出: ${STATUS_DEV1}" >&2
      ALL_SUCCESS=false
    fi

    echo "========================================"
    echo "[Info] 所有设备任务处理完毕"
    echo "========================================"

    if [ "$ALL_SUCCESS" = true ]; then
      echo "[Success] sample_and_run 执行成功！"
      echo "[Info] 日志文件已保存到 ${LOG_DIR}/ 目录"
    else
      echo "[Error] sample_and_run 执行失败！"
      echo "[Error] 请检查日志: ${LOG_DIR}/"
      exit 1
    fi
    ;;
  *)
    echo "错误: 未知目标 ${TARGET}" >&2
    exit 1
    ;;
esac