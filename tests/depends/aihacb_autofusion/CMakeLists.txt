# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

file(GLOB_RECURSE ASC_SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        "src/*.cc"
        "${AIR_CODE_DIR}/base/ascgen-dev/autofuse/*.cpp"
        "${AIR_CODE_DIR}/base/ascgen-dev/autofuse/lowering/*.cpp"
        "${AIR_CODE_DIR}/base/ascgen-dev/autofuse/can_fuse/*.cpp"
        "${AIR_CODE_DIR}/base/ascgen-dev/autofuse/post_process/*.cpp"
        "${AIR_CODE_DIR}/base/ascgen-dev/autofuse/utils/*.cpp"
        )

add_library(aihacb_autofusion_stub SHARED
        ${ASC_SRC_FILES}
        )

add_dependencies(aihacb_autofusion_stub metadef_graph)

target_compile_definitions(aihacb_autofusion_stub PRIVATE
        PROTOBUF_INLINE_NOT_IN_HEADERS=0
        google=ascend_private
        )

target_include_directories(aihacb_autofusion_stub PRIVATE
        "src/"
        ${AIR_CODE_DIR}/
        ${AIR_CODE_DIR}/compiler
        ${AIR_CODE_DIR}/base/ascgen-dev/autofuse
        ${AIR_CODE_DIR}/base/ascgen-dev/autofuse/lowering
        ${AIR_CODE_DIR}/base/ascgen-dev/autofuse/can_fuse
        ${AIR_CODE_DIR}/base/ascgen-dev/autofuse/post_process
        ${AIR_CODE_DIR}/base/ascgen-dev/autofuse/utils
        ${AIR_CODE_DIR}/base/ascgen-dev/inc
        ${METADEF_DIR}/inc/
        ${AIR_CODE_DIR}/base/ascgen-dev/ascir/meta
        ${CMAKE_BINARY_DIR}/proto/metadef_protos
        ${CMAKE_BINARY_DIR}/proto/graphengine_protos
        )

target_link_libraries(aihacb_autofusion_stub PRIVATE
        intf_pub_cxx17
        metadef_headers
        mmpa_headers
        json
        ascend_protobuf
        c_sec
        ascend_protobuf
        )

#stub_module(aihacb_autofusion aihacb_autofusion_stub)
stub_module(aihac_autofusion aihacb_autofusion_stub)