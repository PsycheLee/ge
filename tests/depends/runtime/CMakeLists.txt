# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

add_library(runtime_stub SHARED src/runtime_stub.cc)
target_compile_options(runtime_stub PRIVATE -g)
target_include_directories(runtime_stub PRIVATE ${CMAKE_CURRENT_LIST_DIR}/src
        ${AIR_CODE_DIR}
        ${AIR_CODE_DIR}/inc
        ${AIR_CODE_DIR}/inc/graph_metadef
        ${AIR_CODE_DIR}/inc/framework
        ${AIR_CODE_DIR}/runtime/v1
        ${AIR_CODE_DIR}/base
        ${ASCEND_INSTALL_PATH}/include/external)
target_link_libraries(runtime_stub
    PRIVATE
        intf_llt_pub
        c_sec
        cce_headers
        msprof_headers
        datagw_headers
        unified_dlog
    PUBLIC
        runtime_headers
)

stub_module(runtime runtime_stub)
