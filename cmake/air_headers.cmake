# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

include_guard(GLOBAL)

add_library(air_headers INTERFACE)
target_include_directories(air_headers INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/../inc>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/../inc/external>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/../inc/framework>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/../compiler/graphcompiler/engines/nneng/inc>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/../compiler/graphcompiler/engines/nneng/inc/common>
    $<INSTALL_INTERFACE:include/graph>
    $<INSTALL_INTERFACE:include/air>
    $<INSTALL_INTERFACE:include/air/external>
    $<INSTALL_INTERFACE:include/air/framework>
    $<INSTALL_INTERFACE:include/air/nneng>
    $<INSTALL_INTERFACE:include/air/nneng/common>
    ${ASCEND_INSTALL_PATH}/include
    ${ASCEND_INSTALL_PATH}/include/graph
)
