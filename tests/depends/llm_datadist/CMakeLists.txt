# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

add_library(llm_mmpa_stub SHARED
        "${AIR_CODE_DIR}/tests/depends/llm_datadist/src/mmpa_stub.cc"
)

target_include_directories(llm_mmpa_stub PRIVATE
        ${METADEF_DIR}/inc
        ${METADEF_DIR}/inc/external
        ${AIR_CODE_DIR}/inc
        ${AIR_CODE_DIR}/inc/external
        ${AIR_CODE_DIR}
        ${AIR_CODE_DIR}/base
        ${AIR_CODE_DIR}/tests
        ${AIR_CODE_DIR}/tests/depends/llm_datadist/src
)

target_link_libraries(llm_mmpa_stub PRIVATE
        graphengine
        -Wl,-as-needed
        ${AIR_COMMON_LINK_OPTION}
)

target_compile_options(llm_mmpa_stub PRIVATE
        ${AIR_COMMON_COMPILE_OPTION}
)

set(LLM_ENGINE_BASE_SRCS
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/cache_engine.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/cache_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/swap_impl.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/llm_ge_api.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/llm_utils.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/llm_req_queue.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/llm_common.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/link_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/flow_graph_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/llm_flow_model_saver.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/llm_flow_service.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/offline_model_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/prompt/prompt_batch_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/prompt/prompt_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/prompt/prompt_model_executor.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/block_space_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/decoder/decoder_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/decoder/batch_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/decoder/decoder_model_executor.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/decoder/kv_cache_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/decoder/decoder_scheduler.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/priority_schedule/priority_schedule_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/llm_engine.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/llm_datadist.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/llm_error_codes.cc"
        "${AIR_CODE_DIR}/tests/depends/llm_datadist/src/cache_engine_stubs.cc"
)

add_library(llm_engine_base SHARED
        ${LLM_ENGINE_BASE_SRCS}
)

target_include_directories(llm_engine_base PRIVATE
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
        ${CMAKE_BINARY_DIR}/proto/data_flow_protos
        ${AIR_CODE_DIR}/runtime/llm_datadist/v1
        ${AIR_CODE_DIR}/runtime/llm_datadist/v1/common
        ${AIR_CODE_DIR}/runtime/llm_datadist/v1/prompt
        ${AIR_CODE_DIR}/runtime/llm_datadist/v1/decoder
        ${AIR_CODE_DIR}/runtime/llm_datadist/v1/priority_schedule
        ${AIR_CODE_DIR}/tests/depends/llm_datadist/src
)

target_link_libraries(llm_engine_base PRIVATE
        intf_pub
        graphengine
        flow_graph ascendcl_stub
        gert_op_impl ge_graph_dsl ge_runtime_stub llm_mmpa_stub
        -Wl,-as-needed
        ${AIR_COMMON_LINK_OPTION}
)

target_compile_options(llm_engine_base PRIVATE
        ${AIR_COMMON_COMPILE_OPTION}
)

file(GLOB LLM_V2_SRC_LIST
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/api/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/adxl/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/common/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/link_mgr/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/cache_mgr/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/hccl/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/common/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/fsm/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/utils/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/data_transfer/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/memory/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/memory/allocator/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/memory/config/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/memory/span/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/memory/type/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/memory/util/*.cc"
)
message("LLM_V2_SRC_LIST = ${LLM_V2_SRC_LIST}")

add_library(llm_datadist_base SHARED
        ${LLM_V2_SRC_LIST}
)

target_include_directories(llm_datadist_base PRIVATE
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

target_link_libraries(llm_datadist_base PRIVATE
        intf_pub ascendcl_stub	
        gert_op_impl ge_runtime_stub llm_mmpa_stub
        -Wl,-as-needed
        ${AIR_COMMON_LINK_OPTION}
)

target_compile_options(llm_datadist_base PRIVATE
        ${AIR_COMMON_COMPILE_OPTION}
)