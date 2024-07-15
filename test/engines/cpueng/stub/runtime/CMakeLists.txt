# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

add_library(runtime_aicpu_stub SHARED
    ${CMAKE_CURRENT_SOURCE_DIR}/src/runtime_stub.cpp
)

target_compile_options(runtime_aicpu_stub PRIVATE
    -std=c++11
    -fPIC
)

target_link_libraries(runtime_aicpu_stub
    PRIVATE
        c_sec
        -ldl
        -lrt
        intf_pub
        cce_headers
        msprof_headers
    PUBLIC
        runtime_headers
)
