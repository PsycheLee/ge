#!/usr/bin/env bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${SCRIPT_DIR}"
BUILD_DIR="${PROJECT_DIR}/build"
OUTPUT_DIR="${PROJECT_DIR}/output"
AIR_PATH="${OUTPUT_DIR}/single_add.air"
OM_PATH="${OUTPUT_DIR}/single_add.om"
MODEL_EXEC_INPUT="${BUILD_DIR}/add_model.om"

info() {
  echo "[INFO] $*"
}

error() {
  echo "[ERROR] $*" >&2
}

detect_jobs() {
  if command -v nproc >/dev/null 2>&1; then
    nproc
    return
  fi
  echo 8
}

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
  error "ASCEND_HOME_PATH is empty. Please source CANN set_env.sh first."
  exit 1
fi

mkdir -p "${BUILD_DIR}" "${OUTPUT_DIR}"

JOBS="$(detect_jobs)"

info "Step 1/5: configure and build sample targets"
cmake -S "${PROJECT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j"${JOBS}"
cmake --install "${BUILD_DIR}"

info "Step 2/5: export AIR graph"
rm -f "${AIR_PATH}"
(
  cd "${OUTPUT_DIR}"
  "${BUILD_DIR}/compilable_add_demo_ir"
)

if [[ ! -f "${AIR_PATH}" ]]; then
  error "AIR file was not generated: ${AIR_PATH}"
  exit 1
fi

info "Step 3/5: convert AIR to OM by ATC"
rm -f "${OM_PATH}"
bash "${PROJECT_DIR}/build_atc.sh"

if [[ ! -f "${OM_PATH}" ]]; then
  error "OM file was not generated: ${OM_PATH}"
  exit 1
fi

info "Step 4/5: prepare model file for model_exec"
cp -f "${OM_PATH}" "${MODEL_EXEC_INPUT}"

info "Step 5/5: run model_exec"
(
  cd "${BUILD_DIR}"
  ./compilable_add_model_exec
)

info "Sample pipeline finished."
