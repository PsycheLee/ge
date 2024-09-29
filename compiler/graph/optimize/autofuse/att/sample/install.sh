#!/bin/bash
# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================


# 检查是否提供了输出路径
if [ -z "$1" ]; then
  echo "Usage: ./install.sh output_path"
  exit 1
fi

# 获取当前脚本的目录
SCRIPT_DIR=$(cd $(dirname "$0") && pwd)

# 获取上级目录
PARENT_DIR=$(dirname "$SCRIPT_DIR")

# 目标输出路径
OUTPUT_PATH=$1
OUTPUT_SAMPLE_DIR=${OUTPUT_PATH}/sample/

PrepareAscirDepends() {
  # depends的目录
  DEPENDS_PATH_DIR=${OUTPUT_SAMPLE_DIR}"depends/"
  ASCIR_RELATIVE_PATH="ascir/"
  ASCIR_PATH=${PARENT_DIR}/${ASCIR_RELATIVE_PATH}
  # TODO it will deleted when ascir_ops.h and libascir_meta.so is in pkg, copy ascir depends
  if [ ! -d ${DEPENDS_PATH_DIR} ]; then
    echo "mkdir ${DEPENDS_PATH_DIR}"
    mkdir ${DEPENDS_PATH_DIR}
  fi
  if [ ! -d ${DEPENDS_PATH_DIR}${ASCIR_RELATIVE_PATH} ]; then
    echo "cp -rf ${ASCIR_PATH} ${DEPENDS_PATH_DIR}${ASCIR_RELATIVE_PATH}"
    cp -rf ${ASCIR_PATH} ${DEPENDS_PATH_DIR}${ASCIR_RELATIVE_PATH}
  fi
}

# 检查输出路径是否存在，如果不存在，则创建它
if [ ! -d "$OUTPUT_SAMPLE_DIR" ]; then
  mkdir -p "$OUTPUT_SAMPLE_DIR"
fi

# 复制当前目录下的所有文件到输出路径，除了install.sh
cp -r -- "$SCRIPT_DIR"/* "$OUTPUT_SAMPLE_DIR"
# 复制依赖
PrepareAscirDepends
# 排除install.sh
rm -f "$OUTPUT_SAMPLE_DIR/install.sh"

# 修改同级目录下build.sh中的PROJECT_PATH环境变量
BUILD_SCRIPT_PATH="$SCRIPT_DIR/build.sh"

if [ -f "$BUILD_SCRIPT_PATH" ]; then
  sed -i "s|^export ATT_PROJECT_PATH=.*|export ATT_PROJECT_PATH=$PARENT_DIR|" "$BUILD_SCRIPT_PATH"
  echo "Updated ATT_PROJECT_PATH in build.sh to $PARENT_DIR"
else
  echo "build.sh not found in the same directory as install.sh"
fi

echo "Files have been copied to $OUTPUT_SAMPLE_DIR"
