# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

#########
file(GLOB_RECURSE SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
add_library(bautofusion SHARED
        ${SOURCES}
)

add_dependencies(bautofusion metadef_graph_protos_obj)

target_compile_definitions(bautofusion PRIVATE
    PROTOBUF_INLINE_NOT_IN_HEADERS=0
    google=ascend_private
)

target_include_directories(bautofusion PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_options(bautofusion PRIVATE
        -fvisibility=default
        -O2
        -Werror
        -fno-common
        -Wextra
        -Wfloat-equal
)

target_link_libraries(bautofusion PUBLIC
        graph
        slog
        graph_base
        slog_headers
        mmpa_headers
        metadef_headers
        error_manager
        ascend_protobuf
        c_sec
        json
        aihac_symbolizer
        optimize
)