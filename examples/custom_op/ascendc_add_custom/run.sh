#!/bin/bash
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
set +u

# 环境校验
if [[ -z "${ASCEND_HOME_PATH}" ]]; then
    echo "[ERROR] ASCEND_HOME_PATH not set! Please source Ascend toolkit env first."
    exit 1
fi

BUILD_DIR="build"
if [[ ! -d "${BUILD_DIR}" ]]; then
  echo "[Info] 创建构建目录 ${BUILD_DIR}"
  mkdir -p "${BUILD_DIR}"
fi

echo "[Info] 开始编译GE入图交付件（AscendC + PyTorch）"
cmake -S . -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release -DASCEND_HOME_PATH=${ASCEND_HOME_PATH}
cmake --build "${BUILD_DIR}" -j"$(nproc)"
cmake --install "${BUILD_DIR}"

echo "[Info] 编译完成！请设置环境变量："
echo "export ASCEND_CUSTOM_OPP_PATH=$(pwd)/build_out:\$ASCEND_CUSTOM_OPP_PATH"

