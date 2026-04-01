#!/usr/bin/env bash

# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set -euo pipefail

usage() {
    cat <<EOF
Usage: $0 [OPTIONS]

选项:
  -t, --target TARGET   指定执行目标 (build_model|run_infer|sample_and_run_python)
  -h, --help            显示此帮助信息
EOF
    exit 0
}

TARGET="sample_and_run_python"
BUILD_DIR="build"
SHOWCASE_DIR="src"
INSTALL_LIB_DIR="${BUILD_DIR}/whl_package"
MODEL_PATH="${OFFLINE_MODEL_PATH:-${PWD}/${BUILD_DIR}/offline_add.om}"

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

VALID_TARGETS=("build_model" "run_infer" "sample_and_run_python")
if [[ ! " ${VALID_TARGETS[*]} " =~ " ${TARGET} " ]]; then
    echo "错误: 无效目标 '${TARGET}'。有效目标: ${VALID_TARGETS[*]}" >&2
    exit 1
fi

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    echo "ERROR 环境变量 ASCEND_HOME_PATH 未配置" >&2
    echo "ERROR 请先执行: source /usr/local/Ascend/cann/set_env.sh" >&2
    exit 1
fi

ARCH=$(uname -m)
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

ASCEND_LIB_DIR="${ASCEND_HOME_PATH}/lib64"
export LD_LIBRARY_PATH="${ASCEND_LIB_DIR}:${LD_LIBRARY_PATH:-}"

prepare_example_python_env() {
    rm -rf "${BUILD_DIR}"
    mkdir -p "${BUILD_DIR}"
    cmake -S . -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
    cmake --build "${BUILD_DIR}" --target build_es_all -j"$(nproc)"
    pip install --force-reinstall --upgrade --target "./${INSTALL_LIB_DIR}" "./${BUILD_DIR}/output/whl/es_all-1.0.0-py3-none-any.whl"
    export LD_LIBRARY_PATH="${PWD}/${BUILD_DIR}/output/lib64:${LD_LIBRARY_PATH}"
    export PYTHONPATH="${PWD}/${INSTALL_LIB_DIR}:${PYTHONPATH:-}"
}

precheck_python_modules() {
    python3 - <<'PY'
import importlib
import sys

try:
    importlib.import_module("acl")
except Exception as exc:
    raise SystemExit(f"ERROR: 无法导入 pyACL 模块 acl: {exc}")

try:
    from ge.aclgrph import aclgrphBuildModel, aclgrphSaveModel, aclgrphBundleBuildModel, aclgrphBundleSaveModel
except Exception as exc:
    raise SystemExit(
        "ERROR: 当前 Python 环境中的 ge 包不包含离线编译接口，请先安装当前仓构建出的 ge_py wheel。"
        f"\n具体导入错误: {exc}"
    )
PY
}

run_build_model() {
    local cmd=(python3 "${SHOWCASE_DIR}/build_add_model.py" --model-path "${MODEL_PATH}")
    if [[ -n "${GE_IR_SOC_VERSION:-}" ]]; then
        cmd+=(--soc-version "${GE_IR_SOC_VERSION}")
    fi
    "${cmd[@]}"
}

run_infer() {
    python3 "${SHOWCASE_DIR}/run_add_model.py" \
        --model-path "${MODEL_PATH}" \
        --device-id "${ACL_DEVICE_ID:-0}"
}

echo "[Info] 目标设置为: ${TARGET}"
echo "[Info] 检测到系统架构: ${ARCH}"
echo "[Info] 使用 ASCEND 架构: ${ASCEND_ARCH}"
echo "[Info] 模型输出路径: ${MODEL_PATH}"

prepare_example_python_env
#precheck_python_modules

case "${TARGET}" in
    build_model)
        run_build_model
        ;;
    run_infer)
        run_infer
        ;;
    sample_and_run_python)
        run_build_model
        run_infer
        ;;
esac
