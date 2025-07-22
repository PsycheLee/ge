# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

cmake_minimum_required(VERSION 3.7)
project(llm_engine)
set(METADEF_DIR ${AIR_CODE_DIR}/base/ascgen-dev/base/metadef)
set(INC_DIR
        "${AIR_CODE_DIR}/"
        "${AIR_CODE_DIR}/inc"
        "${AIR_CODE_DIR}/inc/external"
        "${AIR_CODE_DIR}/inc/common"
        "${AIR_CODE_DIR}/inc/framwork"
        "${METADEF_DIR}/inc"
        "${AIR_CODE_DIR}/base/"
        "${AIR_CODE_DIR}/executor"
        "${AIR_CODE_DIR}/runtime/v1"
        "${AIR_CODE_DIR}/runtime/v2"
        "${AIR_CODE_DIR}/runtime/v2/engine"
        "${CMAKE_CURRENT_LIST_DIR}/"
        "${CMAKE_CURRENT_LIST_DIR}/v2"
        "${CMAKE_CURRENT_LIST_DIR}/v2/fsm"
        "${CMAKE_CURRENT_LIST_DIR}/common"
        "${CMAKE_CURRENT_LIST_DIR}/prompt"
        "${CMAKE_CURRENT_LIST_DIR}/base/"
        "${CMAKE_CURRENT_LIST_DIR}/priority_schedule/"
        "${CMAKE_BINARY_DIR}/proto/graphengine_protos/"
        )
add_definitions(-D_GLIBCXX_USE_CXX11_ABI=0)

file(GLOB LLM_SRC_LIST
        "${CMAKE_CURRENT_LIST_DIR}/api/*.cc"
        "${CMAKE_CURRENT_LIST_DIR}/v2/*.cc"
        "${CMAKE_CURRENT_LIST_DIR}/v2/fsm/*.cc"
        "${CMAKE_CURRENT_LIST_DIR}/v2/utils/*.cc"
        "${CMAKE_CURRENT_LIST_DIR}/v2/data_transfer/*.cc"
        "${CMAKE_CURRENT_LIST_DIR}/common/*.cc"
        "${CMAKE_CURRENT_LIST_DIR}/prompt/*.cc"
        "${CMAKE_CURRENT_LIST_DIR}/decoder/*.cc"
        "${CMAKE_CURRENT_LIST_DIR}/*.cc"
        "${CMAKE_CURRENT_LIST_DIR}/priority_schedule/*.cc"
        )

message("llm_engine utils: ${CMAKE_CURRENT_LIST_DIR}")
message("llm_engine CMAKE_BINARY_DIR: ${CMAKE_BINARY_DIR}")
message("llm_engine AIR_CODE_DIR: ${AIR_CODE_DIR}")

add_library(llm_engine SHARED ${LLM_SRC_LIST})

target_include_directories(llm_engine PRIVATE ${INC_DIR})

target_compile_options(llm_engine PRIVATE
        -ftrapv
        -O2
        -fno-common
        -Wfloat-equal
        -Wall
        -Werror
        -Wextra)

target_link_libraries(llm_engine PRIVATE
        $<BUILD_INTERFACE:intf_pub>
        $<BUILD_INTERFACE:slog_headers>
        $<BUILD_INTERFACE:mmpa_headers>
        $<BUILD_INTERFACE:hccl_headers>
        PUBLIC c_sec
        alog
        graph
        graph_base
        gert
        ge_compiler
        ge_runner
        flow_graph
        json
        runtime_headers
        msprof_headers
        ascend_protobuf
        -O2 -fPIC -Wextra -Wfloat-equal
        )

set(INSTALL_LIBRARY_DIR lib)
install(TARGETS llm_engine OPTIONAL
        EXPORT llm_engine-targets
        LIBRARY DESTINATION ${INSTALL_LIBRARY_DIR}
        RUNTIME DESTINATION ${INSTALL_LIBRARY_DIR})

add_library(llm_datadist SHARED ${LLM_SRC_LIST})

target_include_directories(llm_datadist PRIVATE ${INC_DIR})

target_compile_options(llm_datadist PRIVATE
        -ftrapv
        -O2
        -fno-common
        -Wfloat-equal
        -Wall
        -Werror
        -Wextra)

target_link_libraries(llm_datadist PRIVATE
        $<BUILD_INTERFACE:intf_pub>
        $<BUILD_INTERFACE:slog_headers>
        $<BUILD_INTERFACE:mmpa_headers>
        $<BUILD_INTERFACE:hccl_headers>
        PUBLIC c_sec
        alog
        graph
        graph_base
        gert
        ge_compiler
        ge_runner
        flow_graph
        json
        runtime_headers
        msprof_headers
        ascend_protobuf
        -O2 -fPIC -Wextra -Wfloat-equal
        )

set(INSTALL_LIBRARY_DIR lib)
install(TARGETS llm_datadist OPTIONAL
        EXPORT llm_datadist-targets
        LIBRARY DESTINATION ${INSTALL_LIBRARY_DIR}
        RUNTIME DESTINATION ${INSTALL_LIBRARY_DIR})
