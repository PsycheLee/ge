#!/bin/bash -euo pipefail
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

echo "Start running custom es api sample"

if [ -z "${ASCEND_INSTALL_PATH}" ]; then
    echo "ASCEND_INSTALL_PATH does not exist"
    exit 1
fi

if [[ "${ASCEND_INSTALL_PATH}" != */latest ]]; then
  echo "ERROR 环境变量请设置至 /latest 层级 当前值为： ${ASCEND_INSTALL_PATH}" >&2
  exit 1
fi

echo "ASCEND_INSTALL_PATH is ${ASCEND_INSTALL_PATH}"

echo "Start sourcing setenv.bash"
source "${ASCEND_INSTALL_PATH}/latest/bin/setenv.bash"

if [ -d "build" ]; then
    echo "Deleting build folder"
    rm -rf "build"
    echo "Build folder deleted"
fi

echo "Create and enter build folder"
mkdir build
cd build

echo "Start cmake"
cmake .. && cmake --build .

if [ -f "my_app" ]; then
    echo "Start executing my_app"
    ./my_app
else
    echo "Executable my_app doesn't exist"
fi