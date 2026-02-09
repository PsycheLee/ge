#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# ----------------------------------------------------------------------------
set -euo pipefail

# 脚本所在目录
SCRIPT_DIR=$(cd $(dirname $0); pwd)
cd ${SCRIPT_DIR} || exit 1

# 输出目录
OUTPUT_DIR="./outputs"
rm -rf ${OUTPUT_DIR} && mkdir -p ${OUTPUT_DIR}

# 获取TF编译参数
TF_CFLAGS=$(python3 -c 'import tensorflow as tf; print(" ".join(tf.sysconfig.get_compile_flags()))')
TF_LFLAGS=$(python3 -c 'import tensorflow as tf; print(" ".join(tf.sysconfig.get_link_flags()))')

# 编译TF自定义算子so
g++ -std=c++14 -shared \
    add_ascendc_tf.cc \
    -o ${OUTPUT_DIR}/libascendc_custom_ops.so \
    -fPIC ${TF_CFLAGS} ${TF_LFLAGS} \
    -O2 -Wall

echo "[INFO] TF custom op so generated: ${OUTPUT_DIR}/libascendc_custom_ops.so"
