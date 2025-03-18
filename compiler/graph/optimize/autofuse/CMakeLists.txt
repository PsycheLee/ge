# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

file(GLOB_RECURSE AUTO_FUSE_SRC CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/*.cc")

add_library(aihac_autofusion SHARED ${AUTO_FUSE_SRC})
add_dependencies(aihac_autofusion
        graphengine_protos
)
target_include_directories(aihac_autofusion PRIVATE
        ${AIR_CODE_DIR}
        ${AIR_CODE_DIR}/inc
        ${AIR_CODE_DIR}/inc/framework
        ${AIR_CODE_DIR}/compiler
        ${ASCGEN_DIR}/inc
        ${AIR_CODE_DIR}/compiler/graph/optimize/autofuse
        ${AIR_CODE_DIR}/base/ascgen-dev/inc
        ${AIR_CODE_DIR}/base
        ${CMAKE_BINARY_DIR}
        ${CMAKE_BINARY_DIR}/proto/graphengine_protos
)
target_compile_options(aihac_autofusion PRIVATE ${AIR_COMMON_COMPILE_OPTION})
target_link_options(aihac_autofusion PRIVATE ${AIR_COMMON_LINK_OPTION})
target_compile_definitions(aihac_autofusion PRIVATE
        PROTOBUF_INLINE_NOT_IN_HEADERS=0
        REUSE_MEMORY=1
        FMK_SUPPORT_DUMP
        google=ascend_private
        $<$<STREQUAL:${ENABLE_OPEN_SRC},True>:ONLY_COMPILE_OPEN_SRC>
        FUNC_VISIBILITY
)
target_link_libraries(aihac_autofusion PRIVATE
        cce_headers
        slog_headers
        mmpa_headers
        metadef_headers
        error_manager
        ascend_protobuf
        c_sec
        json
        aihac_ir
        aihac_symbolizer
        aihac_ir_register
        aihac_codegen
        aihacb_autofusion
        $<$<NOT:$<STREQUAL:${TARGET_SYSTEM_NAME},Android>>:-lrt>
        -ldl
        slog
        intf_pub_cxx17
)
