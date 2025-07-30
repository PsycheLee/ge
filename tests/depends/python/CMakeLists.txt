# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

set(LLM_ENGINE_WRAPPER_SRC_FILES
        "${AIR_CODE_DIR}/python/llm_wrapper/llm_wrapper.cc"
        "${AIR_CODE_DIR}/python/llm_wrapper/llm_tensor.cc"
        "${AIR_CODE_DIR}/python/llm_wrapper/llm_engine_wrapper.cc"
        "${AIR_CODE_DIR}/python/llm_wrapper/llm_datadist_wrapper.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/llm_ge_api.cc")

add_library(llm_wrapper MODULE
        ${LLM_ENGINE_WRAPPER_SRC_FILES}
)

target_include_directories(llm_wrapper PRIVATE
        ${HI_PYTHON_INC}
        ${pybind11_INCLUDE_DIR}
        ${METADEF_DIR}/inc
        ${METADEF_DIR}/inc/external
        ${AIR_CODE_DIR}/inc
        ${AIR_CODE_DIR}/inc/external
        ${AIR_CODE_DIR}
        ${AIR_CODE_DIR}/base
        ${AIR_CODE_DIR}/tests/framework/ge_running_env/include
        ${AIR_CODE_DIR}/dflow/deployer
        ${AIR_CODE_DIR}/runtime/v2
        ${AIR_CODE_DIR}/runtime/deploy/deployer/device_mgr
        ${CMAKE_BINARY_DIR}/proto/ge
        ${CMAKE_BINARY_DIR}/proto/ge/proto
        ${AIR_CODE_DIR}/runtime/llm_datadist/v1
        ${AIR_CODE_DIR}/runtime/llm_datadist/v1/common
        ${AIR_CODE_DIR}/runtime/llm_datadist/v1/prompt
        ${AIR_CODE_DIR}/runtime/llm_datadist/v1/decoder
        ${AIR_CODE_DIR}/runtime/llm_datadist/v1/priority_schedule
        ${AIR_CODE_DIR}/tests/depends/llm_datadist/src
)

target_link_libraries(llm_wrapper PRIVATE
        intf_pub
        llm_engine_base
        graphengine
        gert_op_impl ge_graph_dsl ge_runtime_stub
        -Wl,-as-needed
        ${AIR_COMMON_LINK_OPTION}
)

set_target_properties(llm_wrapper
        PROPERTIES
        PREFIX ""
)

target_compile_options(llm_wrapper PRIVATE
        ${AIR_COMMON_COMPILE_OPTION}
        -std=c++11
        -Xlinker -export-dynamic
)

set(LLM_DATADIST_WRAPPER_SRC_FILES
        "${AIR_CODE_DIR}/python/llm_wrapper/llm_wrapper_v2.cc"
        "${AIR_CODE_DIR}/python/llm_wrapper/llm_datadist_v2_wrapper.cc")

add_library(llm_datadist_wrapper MODULE
        ${LLM_DATADIST_WRAPPER_SRC_FILES}
)

target_include_directories(llm_datadist_wrapper PRIVATE
        ${HI_PYTHON_INC}
        ${pybind11_INCLUDE_DIR}
        ${METADEF_DIR}/inc
        ${METADEF_DIR}/inc/external
        ${AIR_CODE_DIR}/inc
        ${AIR_CODE_DIR}/inc/framework
        ${AIR_CODE_DIR}/inc/external
        ${AIR_CODE_DIR}
        ${AIR_CODE_DIR}/tests/framework/ge_running_env/include
        ${AIR_CODE_DIR}/dflow/deployer
        ${AIR_CODE_DIR}/runtime/v2
        ${AIR_CODE_DIR}/runtime/deploy/deployer/device_mgr
        ${CMAKE_BINARY_DIR}/proto/ge
        ${CMAKE_BINARY_DIR}/proto/ge/proto
        ${AIR_CODE_DIR}/runtime/llm_datadist/v2
        ${AIR_CODE_DIR}/tests/depends/llm_datadist/src
)

target_link_libraries(llm_datadist_wrapper PRIVATE
        intf_pub
        llm_datadist_base ge_runtime_stub
        -Wl,-as-needed
        ${AIR_COMMON_LINK_OPTION}
)

set_target_properties(llm_datadist_wrapper
        PROPERTIES
        PREFIX ""
)

target_compile_options(llm_datadist_wrapper PRIVATE
        ${AIR_COMMON_COMPILE_OPTION}
        -std=c++11
        -Xlinker -export-dynamic
)

add_library(metadef_wrapper MODULE
        "${AIR_CODE_DIR}/python/metadef_wrapper/metadef_wrapper.cc"
)

target_include_directories(metadef_wrapper PRIVATE
        ${HI_PYTHON_INC}
        ${pybind11_INCLUDE_DIR}
        ${METADEF_DIR}/inc
        ${METADEF_DIR}/inc/external
        ${AIR_CODE_DIR}/inc
        ${AIR_CODE_DIR}/inc/external
        ${AIR_CODE_DIR}
        ${CMAKE_BINARY_DIR}/proto/ge
        ${CMAKE_BINARY_DIR}/proto/ge/proto
)

target_link_libraries(metadef_wrapper PRIVATE
        intf_pub
        graphengine
        gert_op_impl ge_graph_dsl ge_runtime_stub
        -Wl,-as-needed
        ${AIR_COMMON_LINK_OPTION}
)

set_target_properties(metadef_wrapper
        PROPERTIES
        PREFIX ""
)

target_compile_options(metadef_wrapper PRIVATE
        ${AIR_COMMON_COMPILE_OPTION}
        -std=c++11
        -Xlinker -export-dynamic
)
