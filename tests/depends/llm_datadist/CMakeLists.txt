# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

set(LLM_ENGINE_BASE_SRCS
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/llm_mem_pool.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/common/cache_engine.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/common/swap_impl.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/common/llm_ge_api.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/common/llm_utils.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/common/llm_req_queue.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/common/llm_common.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/common/link_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/common/flow_graph_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/common/llm_flow_model_saver.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/common/llm_flow_service.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/common/offline_model_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/prompt/prompt_batch_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/prompt/prompt_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/prompt/prompt_model_executor.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/common/block_space_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/decoder/decoder_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/decoder/batch_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/decoder/decoder_model_executor.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/decoder/kv_cache_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/decoder/decoder_scheduler.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/priority_schedule/priority_schedule_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/llm_engine.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/llm_datadist.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/llm_error_codes.cc"
        "${AIR_CODE_DIR}/dflow/compiler/data_flow_graph/data_flow_operators.cc"
        "${AIR_CODE_DIR}/tests/depends/llm_datadist/src/cache_engine_stubs.cc"
        "${AIR_CODE_DIR}/tests/depends/llm_datadist/src/mmpa_stub.cc"
)

file(GLOB LLM_V2_SRC_LIST
        "${AIR_CODE_DIR}/runtime/llm_datadist/llm_datadist_v2.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/llm_datadist_v3.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/llm_datadist_base.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/api/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/fsm/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/utils/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/data_transfer/*.cc"
)
message("LLM_V2_SRC_LIST = ${LLM_V2_SRC_LIST}")

add_library(llm_engine_base SHARED
        ${LLM_ENGINE_BASE_SRCS}
        ${LLM_V2_SRC_LIST}
)

target_include_directories(llm_engine_base PRIVATE
        ${METADEF_DIR}/inc
        ${METADEF_DIR}/inc/external
        ${AIR_CODE_DIR}/inc
        ${AIR_CODE_DIR}/inc/external
        ${AIR_CODE_DIR}
        ${AIR_CODE_DIR}/tests/framework/ge_running_env/include
        ${AIR_CODE_DIR}/dflow/deployer
        ${AIR_CODE_DIR}/runtime/v2
        ${AIR_CODE_DIR}/runtime/deploy/deployer/device_mgr
        ${CMAKE_BINARY_DIR}/proto/ge
        ${CMAKE_BINARY_DIR}/proto/ge/proto
        ${CMAKE_BINARY_DIR}/proto/data_flow_protos
        ${AIR_CODE_DIR}/runtime/llm_datadist
        ${AIR_CODE_DIR}/runtime/llm_datadist/v2
        ${AIR_CODE_DIR}/runtime/llm_datadist/flow_func
        ${AIR_CODE_DIR}/runtime/llm_datadist/common
        ${AIR_CODE_DIR}/runtime/llm_datadist/prompt
        ${AIR_CODE_DIR}/runtime/llm_datadist/decoder
        ${AIR_CODE_DIR}/runtime/llm_datadist/priority_schedule
        ${AIR_CODE_DIR}/tests/depends/llm_datadist/src
)

target_link_libraries(llm_engine_base PRIVATE
        intf_pub
        graphengine
        flow_graph
        gert_op_impl ge_graph_dsl ge_runtime_stub
        -Wl,-as-needed
        ${AIR_COMMON_LINK_OPTION}
)

target_compile_options(llm_engine_base PRIVATE
        ${AIR_COMMON_COMPILE_OPTION}
)

