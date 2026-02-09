#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# -----------------------------------------------------------------------------------------------------------
set -euo pipefail

# 1. 编译GE自定义算子
BUILD_DIR="build"
rm -rf ${BUILD_DIR} && mkdir -p ${BUILD_DIR}
echo "[INFO] Compile GE custom op..."
cmake -S . -B ${BUILD_DIR} -DCMAKE_BUILD_TYPE=Release
cmake --build ${BUILD_DIR} -j$(nproc)
cmake --install ${BUILD_DIR}

# 2. 编译TF自定义算子
echo "[INFO] Compile TF custom op..."
cd tensorflow && bash build_tf.sh && cd -

# 3. 设置环境变量（临时生效，建议写入~/.bashrc）
export ASCEND_CUSTOM_OPP_PATH=$(pwd)/build_out:${ASCEND_CUSTOM_OPP_PATH:-""}
export LD_LIBRARY_PATH=$(pwd)/tensorflow/outputs:${LD_LIBRARY_PATH:-""}

echo "[INFO] All compile completed!"
echo "[INFO] Env: export ASCEND_CUSTOM_OPP_PATH=$(pwd)/build_out:\$ASCEND_CUSTOM_OPP_PATH"
echo "[INFO] Env: export LD_LIBRARY_PATH=$(pwd)/tensorflow/outputs:\$LD_LIBRARY_PATH"
