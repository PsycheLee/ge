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

set +u
if [[ -z "${ASCEND_HOME_PATH}" ]]; then
  echo -e "ERROR 环境变量ASCEND_HOME_PATH 未配置" >&2
  echo -e "ERROR 请先执行: source /usr/local/Ascend/latest/bin/setenv.bash  " >&2
  exit 1
fi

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