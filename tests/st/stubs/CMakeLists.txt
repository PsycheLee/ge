# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

file(GLOB_RECURSE UTILS_SRCS CONFIGURE_DEPENDS *.cc)

add_library(st_stubs STATIC ${UTILS_SRCS})

target_include_directories(st_stubs PRIVATE
        ${AIR_CODE_DIR}
        ${AIR_CODE_DIR}/inc
        ${METADEF_DIR}/inc
)

target_include_directories(st_stubs PUBLIC
        ./)

target_link_libraries(st_stubs PUBLIC
        intf_pub)

target_compile_definitions(st_stubs PRIVATE
        google=ascend_private
)

target_compile_options(st_stubs PRIVATE
    -O0 -g
    -Wno-deprecated-declarations
    -Wall -Wfloat-equal -Werror
)

set_target_properties(st_stubs PROPERTIES CXX_STANDARD 17)

target_link_libraries(st_stubs PUBLIC ge_graph_dsl ge_running_env GTest::gtest GTest::gmock GTest::gmock_main amct_stub datagw_headers)

add_library(memset_stubs STATIC ${CMAKE_CURRENT_SOURCE_DIR}/src/memset.c)
