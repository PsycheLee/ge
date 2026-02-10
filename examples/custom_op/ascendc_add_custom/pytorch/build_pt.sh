#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set -euo pipefail

# 脚本目录
SCRIPT_DIR=$(cd $(dirname $(realpath $0)); pwd)
cd $SCRIPT_DIR || exit

# 清理旧输出
rm -rf outputs
mkdir -p outputs

# 获取PyTorch编译/链接参数
PT_CFLAGS=$(python3 -c 'import torch; print(" ".join(torch.__config__.cxx_flags().split()))')
PT_INCLUDE=$(python3 -c 'import torch; print(f"-I{torch.utils.cmake_prefix_path}/include")')
PT_LFLAGS=$(python3 -c 'import torch; print(f"-L{torch.utils.cmake_prefix_path}/lib -ltorch -ltorch_cpu -lc10")')
ASCEND_CFLAGS="-I$ASCEND_HOME_PATH/include -I$ASCEND_HOME_PATH/include/graph"
ASCEND_LFLAGS="-L$ASCEND_HOME_PATH/lib64 -lassendcl -llowering"

# 编译PyTorch自定义算子SO
SOURCE_FILES=$(find . -name '*.cpp')
g++ -std=c++17 -shared $SOURCE_FILES \
    -o outputs/libcustom_ops_pt.so \
    -fPIC \
    ${PT_CFLAGS} ${PT_INCLUDE} ${PT_LFLAGS} \
    ${ASCEND_CFLAGS} ${ASCEND_LFLAGS} \
    -O2 -D_GLIBCXX_USE_CXX11_ABI=0

echo "[INFO] PyTorch自定义算子编译完成: $(realpath outputs/libcustom_ops_pt.so)"

