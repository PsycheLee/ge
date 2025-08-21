# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

include_directories(${AIR_CODE_DIR}/tests/)
include_directories(${AIR_CODE_DIR}/tests/ut)
include_directories(${AIR_CODE_DIR}/tests/ut/ge)

MESSAGE("copy st run data from ${AIR_CODE_DIR}/tests/st/st_run_data to ${CMAKE_CURRENT_BINARY_DIR}/")
file(COPY ${AIR_CODE_DIR}/tests/st/st_run_data DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/)

set(PROTO_LIST
        "${METADEF_DIR}/proto/om.proto"
        "${METADEF_DIR}/proto/ge_ir.proto"
        "${METADEF_DIR}/proto/task.proto"
        "${METADEF_DIR}/proto/ge_api.proto"
        "${METADEF_DIR}/proto/insert_op.proto"
        "${METADEF_DIR}/proto/dump_task.proto"
        "${METADEF_DIR}/proto/fwk_adapter.proto"
        "${METADEF_DIR}/proto/op_mapping.proto"
        "${METADEF_DIR}/proto/optimizer_priority.proto"
        "${METADEF_DIR}/proto/ge_api.proto"
        "${METADEF_DIR}/proto/tensorflow/attr_value.proto"
        "${METADEF_DIR}/proto/tensorflow/tensor.proto"
        "${METADEF_DIR}/proto/tensorflow/resource_handle.proto"
        "${METADEF_DIR}/proto/tensorflow/tensor_shape.proto"
        "${METADEF_DIR}/proto/tensorflow/types.proto"
        "${METADEF_DIR}/proto/tensorflow/node_def.proto"
        "${METADEF_DIR}/proto/onnx/ge_onnx.proto"
        "${METADEF_DIR}/proto/var_manager.proto"
        "${METADEF_DIR}/proto/attr_group_base.proto"
        )

protobuf_generate(ge PROTO_SRCS PROTO_HDRS ${PROTO_LIST})

################################################################################
# build graph_engine_test
add_executable(graph_engine_test
    "${AIR_CODE_DIR}/tests/st/testcase/test_static_graph_profiling.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_parallel_partition.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/build_cache_system_test.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_fm_memory_refresh.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_external_allocator_graph.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_summary_and_checkpoint.cc"
    "${AIR_CODE_DIR}/tests/ut/ge/ffts_plus_proto_tools.cc"
    "${AIR_CODE_DIR}/tests/ut/ge/test_tools_task_info.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_main.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_ref_data.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_profiling_start_node.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_iterator_flow_ctrl.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_framework_dummy.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_transdata_fusion_optimize.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_ge_opt_info.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_exception_dumper.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_memory_assign.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_graph_compiler.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_model_loader.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_graph_executor.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_ctrl_flow_execute.cc"
    "${AIR_CODE_DIR}/tests/ut/ge/ffts_plus_proto_tools.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_hccl_dump.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_ge_executor.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_davinci_model_execute.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_ffts_plus_executor.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_known_dynamic_execute.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_online_infer_dynamic.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_folding.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_heterogeneous_runtime.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_ctrl_flow_v2.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_ctrl_flow_compile.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_single_op.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_stream_allocator.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_ge_ir_build.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_dynamic_graph.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_ge_api.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_model_helper.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_profiling_init.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_variable_accelerate.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_single_op_profiling.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_dynamic_stack_execute.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_dynamic_hccl_execute.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_partition_graph.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_atc.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_multi_dims.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_aipp.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_aoe.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_engine.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_dump.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/ffts_dump_test.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_local_engine.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_infershape_and_folding.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_optimize_stage1.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_v1_loop.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_deleted_op.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_merge_shape_n.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_mem_opt_rule.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_memory_api.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_file_constant.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_data_slice.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_swap_pass.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/ffts_plus/scattered_collection_systemtest.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_mem_layout_conflict.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_input_merge_copy.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_concat_notask_pass.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/test_optimization_option.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/dump/static_shape/static_shape_dump_test.cc"
    "${AIR_CODE_DIR}/tests/ut/ge/graph/optimize/graph_lint_unittest.cc"
    "${AIR_CODE_DIR}/tests/st/testcase/common_setup.cc"
     "${AIR_CODE_DIR}/tests/ut/ge/jit_execution/jit_share_graph.cc"
     #"${AIR_CODE_DIR}/tests/st/testcase/test_slice_scheduler.cc"
     #"${AIR_CODE_DIR}/tests/st/testcase/test_slice_scheduler_multi_instance.cc"
)

add_dependencies(graph_engine_test mdat)

target_compile_definitions(graph_engine_test PRIVATE
    $<$<STREQUAL:${ENABLE_OPEN_SRC},True>:ONLY_COMPILE_OPEN_SRC>
    google=ascend_private
)

target_compile_options(graph_engine_test PRIVATE
    -fsanitize=address -fsanitize=leak -fsanitize-recover=address
    -fno-access-control
    -O0 -g
    -Wno-write-strings
    -Wno-deprecated-declarations
    -Wall -Wfloat-equal -Werror
)

target_include_directories(graph_engine_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${AIR_CODE_DIR}
    ${AIR_CODE_DIR}/tests/framework/ge_runtime_stub/include
    ${AIR_CODE_DIR}/tests/framework/ge_running_env/include
    ${AIR_CODE_DIR}/tests/framework/macro_utils
    ${ASCGEN_DIR}/inc
    ${AIR_CODE_DIR}/inc
    ${CMAKE_BINARY_DIR}/proto/data_flow_protos
)

set_target_properties(graph_engine_test PROPERTIES CXX_STANDARD 17)

target_link_libraries(graph_engine_test
    intf_pub
    -fsanitize=address -fsanitize=leak -fsanitize-recover=address
    -Wl,--whole-archive
    graphengine
    flow_graph
    -Wl,--no-whole-archive eager_graph_builder_lib ge_runtime_stub ascendcl_stub
    gert_op_impl eager_graph_builder ge_running_env ge_graph_dsl st_stubs ge_runtime_stub GTest::gtest GTest::gmock GTest::gmock_main
)

################################################################################
# build helper_runtime_test
add_executable(helper_runtime_test
    test_main.cc
    test_helper_runtime.cc
    test_helper_cluster.cc
    test_helper_planner.cc
    test_deployer_daemon.cc
    test_memory_statistic.cc
    data_flow_graph/data_flow_graph_test.cc
    data_flow_graph/data_flow_graph_batch_attr_test.cc
    data_flow_graph/inner_pp_test.cc
    data_flow_runtime/test_data_flow_runtime.cc
    data_flow_runtime/test_npu_sched_model.cc
)

target_compile_definitions(helper_runtime_test PRIVATE
    $<$<STREQUAL:${ENABLE_OPEN_SRC},True>:ONLY_COMPILE_OPEN_SRC>
    google=ascend_private
)

target_include_directories(helper_runtime_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${AIR_CODE_DIR}
    ${AIR_CODE_DIR}/dflow/deployer
    ${AIR_CODE_DIR}/runtime/v2
    ${AIR_CODE_DIR}/runtime/deploy/deployer/device_mgr
    ${AIR_CODE_DIR}/runtime/deploy/abnormal_status_handler
    ${CMAKE_BINARY_DIR}/proto/ge
    ${CMAKE_BINARY_DIR}/proto/ge/proto
    ${ASCGEN_DIR}/inc
    ${AIR_CODE_DIR}/inc
    ${CMAKE_BINARY_DIR}/proto/data_flow_protos
)

set_target_properties(helper_runtime_test PROPERTIES CXX_STANDARD 17)

target_compile_options(helper_runtime_test PRIVATE
    -fsanitize=address -fsanitize=leak -fsanitize-recover=address
    -O0 -g
    -Wno-deprecated-declarations
    -Wall -Wfloat-equal -Werror
)

target_link_libraries(helper_runtime_test
    intf_pub
    #-Wl,--whole-archive
    graphengine helper_runtime
    #-Wl,--no-whole-archive
    gert_op_impl ge_graph_dsl st_stubs ge_running_env ge_runtime_stub ascendcl_stub
    GTest::gtest GTest::gtest_main GTest::gmock GTest::gmock_main
)

################################################################################
# build llm_engine_test
set(LLM_ENGINE_SRC_FILES
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/swap_impl.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/llm_utils.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/llm_ge_api.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/llm_req_queue.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/llm_common.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/swap_impl.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/link_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/flow_graph_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/llm_flow_model_saver.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/prompt/prompt_batch_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/prompt/prompt_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/prompt/prompt_model_executor.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/block_space_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/cache_engine.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/cache_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/offline_model_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/common/llm_flow_service.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/decoder/decoder_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/decoder/batch_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/decoder/decoder_model_executor.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/decoder/kv_cache_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/decoder/decoder_scheduler.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/priority_schedule/priority_schedule_manager.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/llm_engine.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/llm_datadist.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/llm_error_codes.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v1/api/llm_datadist_impl.cc"
)
set(LLM_ENGINE_TEST_FILES
        "${AIR_CODE_DIR}/tests/st/testcase/llm_datadist/test_llm_engine.cc"
        llm_datadist/test_llm_engine_v2.cc
        llm_datadist/test_llm_datadist_v1_api.cc
)
set(LLM_ENGINE_STUB_SRC_FILES
        "${AIR_CODE_DIR}/tests/depends/llm_datadist/src/llm_engine_test_helper.cc"
        "${AIR_CODE_DIR}/tests/depends/llm_datadist/src/cache_engine_stubs.cc"
)

add_executable(llm_engine_test
        ${LLM_ENGINE_SRC_FILES}
        ${LLM_ENGINE_TEST_FILES}
        ${LLM_ENGINE_STUB_SRC_FILES}
        )

target_compile_definitions(llm_engine_test PRIVATE
        $<$<STREQUAL:${ENABLE_OPEN_SRC},True>:ONLY_COMPILE_OPEN_SRC>
        google=ascend_private
        )
target_compile_options(llm_engine_test PRIVATE
        -fsanitize=address -fsanitize=leak -fsanitize-recover=address
        -fno-access-control
        --coverage -fprofile-arcs -ftest-coverage
        -O0
        -g
        -Wno-deprecated-declarations
        -Wall -Wfloat-equal -Werror
        )

target_include_directories(llm_engine_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${AIR_CODE_DIR}
        ${AIR_CODE_DIR}/base
        ${AIR_CODE_DIR}/tests/framework/ge_running_env/include
        ${AIR_CODE_DIR}/dflow/deployer
        ${AIR_CODE_DIR}/runtime/v2
        ${AIR_CODE_DIR}/runtime/deploy/deployer/device_mgr
        ${CMAKE_BINARY_DIR}/proto/ge
        ${CMAKE_BINARY_DIR}/proto/ge/proto
        ${AIR_CODE_DIR}/runtime/llm_datadist/v1
        ${AIR_CODE_DIR}/runtime/llm_datadist/v1/flow_func
        ${AIR_CODE_DIR}/runtime/llm_datadist/v1/common
        ${AIR_CODE_DIR}/runtime/llm_datadist/v1/prompt
        ${AIR_CODE_DIR}/runtime/llm_datadist/v1/decoder
        ${AIR_CODE_DIR}/runtime/llm_datadist/v1/priority_schedule
        ${AIR_CODE_DIR}/tests/depends/llm_datadist/src
        ${ASCGEN_DIR}/inc
        ${CMAKE_BINARY_DIR}/proto/data_flow_protos
        )

set_target_properties(llm_engine_test PROPERTIES CXX_STANDARD 17)

target_link_libraries(llm_engine_test
        intf_pub
        # -Wl,--whole-archive
        graphengine
        flow_graph
        #-Wl,--no-whole-archive
        gert_op_impl ge_graph_dsl ge_runtime_stub ascendcl_stub
        GTest::gtest GTest::gtest_main
        GTest::gmock
#        GTest::gmock_main
        -Wl,--no-as-needed)


set(LLM_DATADIST_TEST_FILES
        llm_datadist/test_data_cache_engine.cc
        llm_datadist/test_llm_datadist_v2_api.cc
        llm_datadist/test_adxl_engine_api.cc
)
set(LLM_DATADIST_STUB_SRC_FILES
        "${AIR_CODE_DIR}/tests/depends/llm_datadist/src/data_cache_engine_test_helper.cc"
)

file(GLOB LLM_V2_SRC_LIST
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/api/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/adxl/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/common/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/cache_mgr/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/link_mgr/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/hccl/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/fsm/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/utils/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/data_transfer/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/memory/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/memory/allocator/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/memory/config/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/memory/span/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/memory/type/*.cc"
        "${AIR_CODE_DIR}/runtime/llm_datadist/v2/memory/util/*.cc")

add_executable(llm_datadist_test
        ${LLM_DATADIST_TEST_FILES}
        ${LLM_DATADIST_STUB_SRC_FILES}
        ${LLM_V2_SRC_LIST}
        )

target_compile_definitions(llm_datadist_test PRIVATE
        $<$<STREQUAL:${ENABLE_OPEN_SRC},True>:ONLY_COMPILE_OPEN_SRC>
        google=ascend_private
        )
target_compile_options(llm_datadist_test PRIVATE
        -fsanitize=address -fsanitize=leak -fsanitize-recover=address
        -fno-access-control
        --coverage -fprofile-arcs -ftest-coverage
        -O0
        -g
        -Wno-deprecated-declarations
        -Wall -Wfloat-equal -Werror
        )

target_include_directories(llm_datadist_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${AIR_CODE_DIR}
        ${AIR_CODE_DIR}/tests/framework/ge_running_env/include
        ${AIR_CODE_DIR}/dflow/deployer
        ${AIR_CODE_DIR}/runtime/v2
        ${AIR_CODE_DIR}/runtime/deploy/deployer/device_mgr
        ${CMAKE_BINARY_DIR}/proto/ge
        ${CMAKE_BINARY_DIR}/proto/ge/proto
        ${AIR_CODE_DIR}/runtime/llm_datadist/v2
        ${AIR_CODE_DIR}/tests/depends/llm_datadist/src
        ${ASCGEN_DIR}/inc
        )

set_target_properties(llm_datadist_test PROPERTIES CXX_STANDARD 17)

target_link_libraries(llm_datadist_test
        intf_pub
        # -Wl,--whole-archive
        graphengine
        #-Wl,--no-whole-archive
        gert_op_impl ge_graph_dsl ge_runtime_stub ascendcl_stub
        GTest::gtest GTest::gtest_main
        GTest::gmock
#        GTest::gmock_main
        -Wl,--no-as-needed)

add_subdirectory(fast_runtime_v2)
add_subdirectory(autofuse)

include(CTest)
enable_testing()
add_test(NAME test COMMAND graph_engine_test)



