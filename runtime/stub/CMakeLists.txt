# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

file(GLOB_RECURSE RUNTIME2_STUB_SRCS CONFIGURE_DEPENDS "${AIR_CODE_DIR}/runtime/stub/*.cc")

set(GERT_INCLUDING_PATH
    ${AIR_CODE_DIR}/base
    ${AIR_CODE_DIR}/runtime/v2
    ${AIR_CODE_DIR}/runtime/v2/engine
    ${AIR_CODE_DIR}/inc
    ${AIR_CODE_DIR}/inc/external
    ${AIR_CODE_DIR}/inc/framework
    ${AIR_CODE_DIR}/executor
    ${CMAKE_BINARY_DIR}
    ${CMAKE_BINARY_DIR}/proto/ge
    ${CMAKE_BINARY_DIR}/proto/ge/proto
    ${CMAKE_BINARY_DIR}/proto/graphengine_protos
)

set(GERT_COMPILE_DEF
    PROTOBUF_INLINE_NOT_IN_HEADERS=0
    google=ascend_private
    $<IF:$<STREQUAL:${TARGET_SYSTEM_NAME},Windows>,OS_TYPE=WIN,OS_TYPE=0>
    $<$<STREQUAL:${TARGET_SYSTEM_NAME},Windows>:SECUREC_USING_STD_SECURE_LIB=0 NOMINMAX>
    $<$<STREQUAL:${ENABLE_OPEN_SRC},True>:ONLY_COMPILE_OPEN_SRC>
    LOG_CPP
)

add_library(gert_stub SHARED ${RUNTIME2_STUB_SRCS})
target_include_directories(gert_stub PRIVATE ${GERT_INCLUDING_PATH})
target_compile_definitions(gert_stub PRIVATE ${GERT_COMPILE_DEF})
target_link_libraries(gert_stub PRIVATE
    intf_pub
    cce_headers
    msprof_headers
    mmpa_headers
    datagw_headers
    ${AIR_COMMON_LINK_OPTION}
    -Wl,--no-as-needed
    runtime
    slog
    error_manager
    c_sec
    -Wl,--as-needed
    json
    $<$<NOT:$<STREQUAL:${TARGET_SYSTEM_NAME},Android>>:-lrt>
    -ldl
)

target_compile_options(gert_stub PRIVATE ${AIR_COMMON_COMPILE_OPTION})

set_target_properties(gert_stub PROPERTIES
    OUTPUT_NAME gert
    LIBRARY_OUTPUT_DIRECTORY stub
)

install(TARGETS gert_stub OPTIONAL
    LIBRARY DESTINATION ${INSTALL_LIBRARY_DIR}/${CMAKE_SYSTEM_PROCESSOR}/stub
)
