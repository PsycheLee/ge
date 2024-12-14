# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

#cmake_minimum_required(VERSION 2.8)

file(GLOB_RECURSE SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
    "src/qos_manager_stub.cc"
)

add_library(qos_manager_stub SHARED
    ${SRC_FILES}
)

target_link_libraries(qos_manager_stub
    PRIVATE
        intf_pub
        msprof_headers
    PUBLIC
        qos_manager_headers
        runtime_headers
)

stub_module(qos_manager qos_manager_stub)