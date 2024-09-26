# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

# ---- Test coverage ----

if (NOT DEFINED PRODUCT_SIDE)
    set(PRODUCT_SIDE "host")
endif ()

set(HELPER_RUNTIME_SRC
    ${AIR_CODE_DIR}/runtime/heterogeneous/common/config/config_parser.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/common/config/rank_table_file_parser.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/common/config/numa_config_manager.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/common/config/configurations.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/common/config/device_debug_config.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/common/config/json_parser.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/common/config/cluster_spec.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/common/data_flow/queue/heterogeneous_exchange_service.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/common/message_handle/message_client.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/common/message_handle/message_server.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/common/data_flow/route/rank_table_builder.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/common/data_flow/event/proxy_event_manager.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/common/mem_grp/memory_group_manager.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/common/subprocess/subprocess_manager.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/common/utils/deploy_location_cpu.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/common/utils/heterogeneous_profiler.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/common/utils/memory_statistic_manager.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/daemon/daemon_client_manager.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/daemon/daemon_service.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/daemon/deployer_daemon_client.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/daemon/model_deployer_daemon.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/heterogeneous_execution_runtime.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/deployer/deploy_context.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/deployer/deploy_state.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/deployer/deployer_authentication.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/deployer/deployer.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/deployer/deployer_model_memory_validator.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/deployer/deployer_proxy.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/deployer/deployer_service_impl.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/deployer/deployer_var_manager.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/deployer/heterogeneous_model_deployer.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/deployer/master_model_deployer.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/abnormal_status_handler/abnormal_status_handler.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/abnormal_status_handler/device_abnormal_status_handler.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/execfwk/executor_manager.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/execfwk/builtin_executor_client.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/execfwk/builtin_proxy_client.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/execfwk/builtin_thread_client.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/execfwk/ps_executor_client.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/execfwk/pne_executor_client.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/execfwk/udf_executor_client.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/execfwk/udf_proxy_client.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/flowrm/flowgw_client.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/flowrm/flowgw_client_manager.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/flowrm/flow_route_manager.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/flowrm/flow_route_planner.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/flowrm/heterogeneous_exchange_deployer.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/flowrm/network_manager.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/flowrm/tsd_client.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/flowrm/cluster/flow_cluster_chief_worker.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/flowrm/cluster/flow_cluster_manager.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/flowrm/cluster/flow_cluster_member_worker.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/flowrm/cluster/flow_cluster_proto_utils.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/flowrm/cluster/flow_cluster_service_impl.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/flowrm/cluster/flow_cluster_worker.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/model_recv/flow_model_receiver.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/model_send/flow_model_sender.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/hcom/cluster/cluster_client.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/hcom/cluster/cluster_data.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/hcom/cluster/cluster_manager.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/hcom/cluster/cluster_parser.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/hcom/cluster/cluster_service_impl.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/hcom/rank_parser.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/resource/deployer_port_distributor.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/resource/device_info.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/resource/node_info.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/resource/heterogeneous_deploy_planner.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/resource/model_load_planner.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/resource/rank_deploy_planner.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/resource/resource_allocator.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/resource/resource_manager.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/resource/spmd_deploy_planner.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/executor/cpu_id_resource_manager.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/executor/cpu_sched_event_dispatcher.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/executor/cpu_sched_model.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/executor/cpu_sched_model_builder.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/executor/cpu_tasks.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/executor/dynamic_model_executor.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/executor/ps_model_builder.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/executor/ps_model_executor.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/executor/event_handler.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/executor/executor_context.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/executor/incremental_model_parser.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/executor/engine_daemon.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/executor/engine_thread.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/executor/server_model_executor.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/executor/sched_task_info.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/executor/npu_sched_model_loader.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/executor/npu_sched_model_configurator.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/executor/proxy_dynamic_model_executor.cc
    ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/hcom/comm_domain_manager.cc
    ${AIR_CODE_DIR}/tests/depends/helper_runtime/src/dgw_client_st_stub.cc
    ${AIR_CODE_DIR}/tests/depends/helper_runtime/src/tsd_client_stub.cc
    ${AIR_CODE_DIR}/tests/depends/helper_runtime/src/caas_dataflow_auth_stub.cc
    ${AIR_CODE_DIR}/tests/depends/helper_runtime/src/re_mem_group_st_stub.cc
    ${AIR_CODE_DIR}/tests/depends/helper_runtime/src/process_utils_stub.cc
    ${AIR_CODE_DIR}/tests/depends/helper_runtime/src/system_utils_stub.cc
#    ${AIR_CODE_DIR}/tests/depends/helper_runtime/src/aicpusd_interface_stub.cc
)

set(GRPC_RELATED_SRC
        ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/rpc/deployer_client.cc
        ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/rpc/deployer_server.cc
        ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/hcom/cluster/cluster_server.cc
        ${AIR_CODE_DIR}/runtime/heterogeneous/deploy/hcom/cluster/cluster_grpc_client.cc
        )

set(GRPC_STUB_SRC
        ${AIR_CODE_DIR}/tests/depends/helper_runtime/src/deployer_client_stub.cc
        ${AIR_CODE_DIR}/tests/depends/helper_runtime/src/cluster_grpc_client_stub.cc
        ${AIR_CODE_DIR}/tests/depends/helper_runtime/src/cluster_server_stub.cc
#        ${AIR_CODE_DIR}/tests/depends/helper_runtime/src/grpc_server_stub.cc
        )

list(APPEND STUB_LIBS
    c_sec
    slog_stub
    runtime_stub
    mmpa_stub
    profiler_stub
    hccl_stub
    qos_manager_stub
    error_manager_stub
    ascend_protobuf
    json
)

# ---- Target : helper runtime ----
set(GRPC_PROTO_LIST
    "${AIR_CODE_DIR}/runtime/heterogeneous/proto/deployer.proto"
    "${AIR_CODE_DIR}/runtime/heterogeneous/proto/cluster.proto"
)

protobuf_generate_grpc(deployer GRPC_PROTO_SRCS GRPC_PROTO_HDRS ${GRPC_PROTO_LIST} "--proto_path=${METADEF_DIR}/proto")

add_library(helper_runtime SHARED
    ${HELPER_RUNTIME_SRC}
    ${GRPC_RELATED_SRC}
    ${GRPC_PROTO_SRCS}
    ${GRPC_PROTO_HDRS}
)

target_compile_definitions(helper_runtime PRIVATE
    $<$<STREQUAL:${ENABLE_OPEN_SRC},True>:ONLY_COMPILE_OPEN_SRC>
    google=ascend_private
)

target_include_directories(helper_runtime PUBLIC
    ${AIR_CODE_DIR}/inc
    ${AIR_CODE_DIR}/inc/external
    ${AIR_CODE_DIR}/inc/framework
    ${CMAKE_BINARY_DIR}/proto_grpc/deployer
    ${AIR_CODE_DIR}
    ${AIR_CODE_DIR}/base
    ${AIR_CODE_DIR}/runtime/v1
    ${AIR_CODE_DIR}/compiler
    ${AIR_CODE_DIR}/runtime
    ${AIR_CODE_DIR}/runtime/v2
    ${AIR_CODE_DIR}/runtime/heterogeneous
    ${CMAKE_BINARY_DIR}/proto
    ${CMAKE_BINARY_DIR}/opensrc/json/include
    ${CMAKE_BINARY_DIR}/grpc_build-prefix/src/grpc_build/include
    ${CMAKE_BINARY_DIR}/protoc_grpc_build-prefix/src/protoc_grpc_build/include
    ${CMAKE_BINARY_DIR}/proto/ge
    ${CMAKE_BINARY_DIR}/proto/ge/proto
)

target_compile_options(helper_runtime PRIVATE
    -g --coverage -fprofile-arcs -ftest-coverage
    -Werror=format
)

target_link_libraries(helper_runtime PUBLIC
    intf_pub
    mmpa_headers
    slog_headers
    metadef_headers
    runtime_headers
    datagw_headers
    ascend_hal_headers
    adump_headers
    gRPC::grpc++
    gRPC::grpc
    -Wl,--no-as-needed
    ${STUB_LIBS}
    memset_stubs
    dl
    -Wl,--as-needed
    -lrt -ldl -lpthread -lgcov
)

set_target_properties(helper_runtime PROPERTIES CXX_STANDARD 11)
#add_dependencies(helper_runtime)


# ---- Target : helper runtime no_grpc ----
set(PROTO_LIST
        "${AIR_CODE_DIR}/runtime/proto/deployer.proto"
        "${AIR_CODE_DIR}/runtime/proto/cluster.proto"
        )

protobuf_generate(deployer PROTO_SRCS PROTO_HDRS ${GRPC_PROTO_LIST} "--proto_path=${METADEF_DIR}/proto")

add_library(helper_runtime_no_grpc SHARED
        ${HELPER_RUNTIME_SRC}
        ${GRPC_STUB_SRC}
        ${PROTO_SRCS}
        ${PROTO_HDRS}
        )

target_compile_definitions(helper_runtime_no_grpc PRIVATE
        $<$<STREQUAL:${ENABLE_OPEN_SRC},True>:ONLY_COMPILE_OPEN_SRC>
        google=ascend_private
        )

target_include_directories(helper_runtime_no_grpc PUBLIC
        ${AIR_CODE_DIR}/inc
        ${AIR_CODE_DIR}/inc/external
        ${AIR_CODE_DIR}/inc/framework
        ${CMAKE_BINARY_DIR}/proto_grpc/deployer
        ${AIR_CODE_DIR}
        ${AIR_CODE_DIR}/base
        ${AIR_CODE_DIR}/runtime/v1
        ${AIR_CODE_DIR}/runtime
        ${AIR_CODE_DIR}/runtime/v2
        ${AIR_CODE_DIR}/runtime/heterogeneous
        ${CMAKE_BINARY_DIR}/proto
        ${CMAKE_BINARY_DIR}/opensrc/json/include
        ${CMAKE_BINARY_DIR}/grpc_build-prefix/src/grpc_build/include
        ${CMAKE_BINARY_DIR}/protoc_grpc_build-prefix/src/protoc_grpc_build/include
        ${CMAKE_BINARY_DIR}/proto/ge
        ${CMAKE_BINARY_DIR}/proto/ge/proto
        )

target_compile_options(helper_runtime_no_grpc PRIVATE
        -g --coverage -fprofile-arcs -ftest-coverage
        -Werror=format
        )

target_link_libraries(helper_runtime_no_grpc PUBLIC
        intf_pub
        mmpa_headers
        slog_headers
        metadef_headers
        -Wl,--no-as-needed
        ${STUB_LIBS}
        dl
        -Wl,--as-needed
        -lrt -ldl -lpthread -lgcov
        )

set_target_properties(helper_runtime_no_grpc PROPERTIES CXX_STANDARD 11)
