# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

# ---- Test coverage ----

if (ENABLE_GE_COV)
    set(COVERAGE_COMPILER_FLAGS "-g --coverage -fprofile-arcs -fPIC -O0 -ftest-coverage")
    set(CMAKE_CXX_FLAGS "${COVERAGE_COMPILER_FLAGS}")
endif()

# ----metadef Proto generate ----
set(PROTO_LIST
    "${METADEF_DIR}/proto/om.proto"
    "${METADEF_DIR}/proto/ge_ir.proto"
    "${METADEF_DIR}/proto/insert_op.proto"
    "${METADEF_DIR}/proto/task.proto"
    "${METADEF_DIR}/proto/dump_task.proto"
    "${METADEF_DIR}/proto/fwk_adapter.proto"
    "${METADEF_DIR}/proto/op_mapping.proto"
    "${METADEF_DIR}/proto/ge_api.proto"
    "${METADEF_DIR}/proto/optimizer_priority.proto"
    "${METADEF_DIR}/proto/onnx/ge_onnx.proto"
    "${METADEF_DIR}/proto/tensorflow/attr_value.proto"
    "${METADEF_DIR}/proto/tensorflow/function.proto"
    "${METADEF_DIR}/proto/tensorflow/graph.proto"
    "${METADEF_DIR}/proto/tensorflow/graph_library.proto"
    "${METADEF_DIR}/proto/tensorflow/node_def.proto"
    "${METADEF_DIR}/proto/tensorflow/op_def.proto"
    "${METADEF_DIR}/proto/tensorflow/resource_handle.proto"
    "${METADEF_DIR}/proto/tensorflow/tensor.proto"
    "${METADEF_DIR}/proto/tensorflow/tensor_shape.proto"
    "${METADEF_DIR}/proto/tensorflow/types.proto"
    "${METADEF_DIR}/proto/tensorflow/versions.proto"
    "${METADEF_DIR}/proto/var_manager.proto"
    "${METADEF_DIR}/proto/flow_model.proto"
    "${METADEF_DIR}/proto/attr_group_base.proto"
    "${METADEF_DIR}/proto/ascendc_ir.proto"
    "${AIR_CODE_DIR}/dflow/base/proto/udf_attr.proto"
    "${AIR_CODE_DIR}/dflow/base/proto/udf_def.proto"
)

protobuf_generate(ge PROTO_SRCS PROTO_HDRS ${PROTO_LIST} "--proto_path=${METADEF_DIR}/proto" TARGET)

# ---- File glob by group ----
file(GLOB_RECURSE METADEF_SRCS CONFIGURE_DEPENDS
    "${METADEF_DIR}/graph/*.cc"
    "${METADEF_DIR}/graph/*.cpp"
    "${METADEF_DIR}/base/utils/file_utils.cc"
    "${METADEF_DIR}/base/common/plugin/plugin_manager.cc"
    "${METADEF_DIR}/base/attr_store.cc"
    "${METADEF_DIR}/base/any_value.cc"
    "${METADEF_DIR}/base/utils/aligned_ptr.cc"
    "${METADEF_DIR}/exe_graph/*.cc"
    "${METADEF_DIR}/register/*.cc"
    "${METADEF_DIR}/register/op_tiling/*.cc"
    "${METADEF_DIR}/register/*.cpp"
    "${METADEF_DIR}/ops/*.cc"
    "${METADEF_DIR}/third_party/transformer/src/*.cc"
    "${METADEF_DIR}/base/*.cc"
)

file(GLOB_RECURSE ASCIR_EXCLUDE_SOURCE CONFIGURE_DEPENDS
        "${METADEF_DIR}/graph/ascendc_ir/utils/mem_utils.cc"
        )

list(REMOVE_ITEM METADEF_SRCS ${ASCIR_EXCLUDE_SOURCE})

file(GLOB_RECURSE METADEF_REGISTER_SRCS CONFIGURE_DEPENDS
    "${METADEF_DIR}/register/*.cc"
    "${METADEF_DIR}/register/op_tiling/*.cc"
    "${METADEF_DIR}/register/*.cpp"
)

file(GLOB_RECURSE PARSER_SRCS CONFIGURE_DEPENDS
    "${PARSER_DIR}/parser/common/*.cc"
    "${PARSER_DIR}/parser/tensorflow/*.cc"
    "${PARSER_DIR}/parser/onnx/*.cc"
)

file(GLOB_RECURSE LOCAL_ENGINE_SRC CONFIGURE_DEPENDS
    "${AIR_CODE_DIR}/compiler/engines/local_engine/*.cc"
)

list(REMOVE_ITEM LOCAL_ENGINE_SRC
    "${AIR_CODE_DIR}/base/host_cpu_engine/host_cpu_engine.cc"
)

file(GLOB_RECURSE NN_ENGINE_SRC CONFIGURE_DEPENDS
    "${AIR_CODE_DIR}/compiler/engines/manager/engine/*.cc"
)

file(GLOB_RECURSE OFFLINE_SRC CONFIGURE_DEPENDS
    "${AIR_CODE_DIR}/compiler/offline/*.cc"
)

file(GLOB_RECURSE EAGER_STYLE_GRAPH_BUILDER_BASE_SRCS CONFIGURE_DEPENDS
    "${AIR_CODE_DIR}/compiler/graph/eager_style_graph_builder/es_generator/*.cc"
    "${AIR_CODE_DIR}/compiler/graph/eager_style_graph_builder/es_base_struct/*.cc"
)

file(GLOB_RECURSE GE_SRCS CONFIGURE_DEPENDS
    "${AIR_CODE_DIR}/base/common/*.cc"
    "${AIR_CODE_DIR}/base/slice/*.cc"
    "${AIR_CODE_DIR}/base/formats/*.cc"
    "${AIR_CODE_DIR}/base/graph/*.cc"
    "${AIR_CODE_DIR}/dflow/base/manager/*.cc"
    "${AIR_CODE_DIR}/dflow/base/model/*.cc"
    "${AIR_CODE_DIR}/dflow/compiler/partition/base/*.cc"
    "${AIR_CODE_DIR}/base/exec_runtime/*.cc"
    "${AIR_CODE_DIR}/base/host_cpu_engine/*.cc"
    "${AIR_CODE_DIR}/compiler/analyzer/*.cc"
    "${AIR_CODE_DIR}/compiler/engines/manager/engine_manager/*.cc"
    "${AIR_CODE_DIR}/compiler/engines/local_engine/*.cc"
    "${AIR_CODE_DIR}/compiler/opt_info/*.cc"
    "${AIR_CODE_DIR}/compiler/generator/*.cc"
    "${AIR_CODE_DIR}/compiler/graph/*.cc"
    "${AIR_CODE_DIR}/compiler/host_kernels/*.cc"
    "${AIR_CODE_DIR}/compiler/inc/*.cc"
    "${AIR_CODE_DIR}/compiler/init/*.cc"
    "${AIR_CODE_DIR}/compiler/ir_build/*.cc"
    "${AIR_CODE_DIR}/compiler/offline/*.cc"
    "${AIR_CODE_DIR}/compiler/engines/manager/opskernel_manager/*.cc"
    "${AIR_CODE_DIR}/compiler/plugin/*.cc"
    "${AIR_CODE_DIR}/dflow/compiler/model/*.cc"
    "${AIR_CODE_DIR}/dflow/compiler/npu/*.cc"
    "${AIR_CODE_DIR}/dflow/compiler/cpu/*.cc"
    "${AIR_CODE_DIR}/dflow/compiler/data_flow_graph/*.cc"
    "${AIR_CODE_DIR}/dflow/compiler/ps/*.cc"
    "${AIR_CODE_DIR}/dflow/compiler/udf/udf_attr_utils.cc"
    "${AIR_CODE_DIR}/dflow/compiler/udf/udf_model_builder.cc"
    "${AIR_CODE_DIR}/dflow/compiler/udf/udf_model.cc"
    "${AIR_CODE_DIR}/dflow/compiler/udf/udf_optimizer.cc"
    "${AIR_CODE_DIR}/dflow/compiler/udf/udf_process_node_engine.cc"
    "${AIR_CODE_DIR}/dflow/compiler/partition/*.cc"
    "${AIR_CODE_DIR}/dflow/compiler/passes/*.cc"
    "${AIR_CODE_DIR}/dflow/compiler/session/*.cc"
    "${AIR_CODE_DIR}/dflow/executor/*.cc"
    "${AIR_CODE_DIR}/tests/depends/helper_runtime/src/system_utils_stub.cc"
    "${AIR_CODE_DIR}/runtime/v1/*.cc"
    "${AIR_CODE_DIR}/runner/*.cc"
)

file(GLOB_RECURSE GE_SUB_ENGINE_SRCS CONFIGURE_DEPENDS
    "${AIR_CODE_DIR}/base/host_cpu_engine/host_cpu_engine.cc"
)

list(REMOVE_ITEM GE_SRCS
    ${NN_ENGINE_SRC}
    ${EAGER_STYLE_GRAPH_BUILDER_BASE_SRCS}
    ${AIR_CODE_DIR}/compiler/offline/main.cc
)

list(APPEND GE_SRCS ${GE_SUB_ENGINE_SRCS})

# First of all, released version of metadef (i.e. libgraph_base.so) does NOT include this.
# Not removing it here (from libmetadef_graph.so) will crash the test when linked together
# with libge_compiler.so (which statically link these proto), due to "File already exists
# in database" error of protobuf.
#
# Still, libgraphengine.a needs this as it includes too many stuffs.
set(COMPILER_LINKED_PROTO_SRCS
    "${CMAKE_BINARY_DIR}/proto/ge/proto/optimizer_priority.pb.cc"
)
list(REMOVE_ITEM PROTO_SRCS ${COMPILER_LINKED_PROTO_SRCS})
list(APPEND GE_SRCS ${COMPILER_LINKED_PROTO_SRCS})
add_library(graphengine_inc INTERFACE)
target_include_directories(graphengine_inc INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${AIR_CODE_DIR}/base"
    "${AIR_CODE_DIR}/compiler"
    "${AIR_CODE_DIR}/runtime/v1"
    "${AIR_CODE_DIR}/runtime/v2"
    "${AIR_CODE_DIR}/runner"
    "${AIR_CODE_DIR}/inc"
    "${AIR_CODE_DIR}"
    "${METADEF_DIR}"
    "${METADEF_DIR}/graph"
    "${AIR_CODE_DIR}/compiler/graph/optimize/autofuse/inc"
    "${AIR_CODE_DIR}/compiler/graph/optimize/autofuse/common"
    "${AIR_CODE_DIR}/inc/external"
    "${AIR_CODE_DIR}/inc/framework/common"
    "${AIR_CODE_DIR}/inc/framework"
    "${AIR_CODE_DIR}/inc/parser"
    "${METADEF_DIR}/inc/external"
    "${METADEF_DIR}/inc/external/graph"
    "${METADEF_DIR}/inc/graph"
    "${AIR_CODE_DIR}/parser/"
    "${AIR_CODE_DIR}/parser/parser/"
    "${AIR_CODE_DIR}/inc/parser/"
    "${AIR_CODE_DIR}/tests/ut/ge"
    "${AIR_CODE_DIR}/tests/ut/common"
    "${CMAKE_BINARY_DIR}"
    "${CMAKE_BINARY_DIR}/proto/ge"
    "${CMAKE_BINARY_DIR}/proto/ge/proto"
    ${CMAKE_BINARY_DIR}/proto/data_flow_protos
)

add_library(ge_metadef_inc INTERFACE)
target_include_directories(ge_metadef_inc INTERFACE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_BINARY_DIR}"
        "${CMAKE_BINARY_DIR}/proto/ge"
        "${CMAKE_BINARY_DIR}/proto/ge/proto"
        )

list(APPEND STUB_LIBS
    c_sec
    slog_stub
    runtime_stub
    mmpa_stub
    platform
    profiler_stub
    hccl_stub
    qos_manager_stub
    error_manager_stub
    ascend_protobuf
    json
)

# ---- Target : metadef graph ----
add_library(metadef_graph SHARED
        ${METADEF_SRCS}
        ${PROTO_SRCS}
        )
add_dependencies(metadef_graph ge)

target_compile_definitions(metadef_graph PRIVATE
        $<$<STREQUAL:${ENABLE_OPEN_SRC},True>:ONLY_COMPILE_OPEN_SRC>
        FMK_SUPPORT_DUMP
        FUNC_VISIBILITY
        )

target_compile_definitions(metadef_graph PUBLIC
        google=ascend_private
        )

target_compile_options(metadef_graph PRIVATE ${AIR_COMMON_COMPILE_OPTION})

target_include_directories(metadef_graph PRIVATE
    ${AIR_CODE_DIR}/inc
    ${AIR_CODE_DIR}/inc/external
    ${AIR_CODE_DIR}/inc/framework
    ${METADEF_DIR}/inc/external/exe_graph
    )

target_link_libraries(metadef_graph PUBLIC
        intf_pub
        metadef_headers
        -Wl,-z,muldefs
        runtime_headers
        ${AIR_COMMON_LINK_OPTION}
        ${STUB_LIBS}
        ge_metadef_inc
        symengine
        Boost::boost
        )


# ---- Target : Local engine ----

add_library(local_engine SHARED
    ${LOCAL_ENGINE_SRC}
)
add_dependencies(local_engine ge)

target_include_directories(local_engine PUBLIC
    "${AIR_CODE_DIR}/compiler/engines/local_engine"
)

target_compile_definitions(local_engine PRIVATE
    google=ascend_private
)

target_compile_options(local_engine PRIVATE
    ${AIR_COV_COMPILE_OPTION}
    -Werror=format
)

target_link_libraries(local_engine PUBLIC
    intf_pub
    metadef_headers
    runtime_headers
    ${STUB_LIBS}
    graphengine_inc
    ${AIR_COMMON_LINK_OPTION}
)

set_target_properties(local_engine PROPERTIES
    OUTPUT_NAME ge_local_engine
)

# ---- Target : engine plugin----
#
add_library(nnengine SHARED
    ${NN_ENGINE_SRC}
)

target_include_directories(nnengine PUBLIC
    "${AIR_CODE_DIR}/compiler/engines/manager/engine"
)

target_compile_definitions(nnengine PRIVATE
    google=ascend_private
)

target_compile_options(nnengine PRIVATE
    ${AIR_COV_COMPILE_OPTION}
    -Werror=format
)

target_link_libraries(nnengine PUBLIC
    intf_pub
    metadef_headers
    ${STUB_LIBS}
    graphengine_inc
    ${AIR_COMMON_LINK_OPTION}
)

#   Targe: engine_conf
add_custom_target(
    engine_conf_json ALL
    DEPENDS ${CMAKE_BINARY_DIR}/engine_conf.json
)

add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/engine_conf.json
    COMMAND cp ${AIR_CODE_DIR}/compiler/engines/manager/engine_manager/engine_conf.json ${CMAKE_BINARY_DIR}/
)

#   Targe: optimizer priority
add_custom_target(
    optimizer_priority_pbtxt ALL
    DEPENDS ${CMAKE_BINARY_DIR}/tests/st/testcase/plugin/opskernel/optimizer_priority.pbtxt
)

add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/tests/st/testcase/plugin/opskernel/optimizer_priority.pbtxt
    COMMAND mkdir -p ${CMAKE_BINARY_DIR}/tests/st/testcase/plugin/opskernel/
    COMMAND cp ${AIR_CODE_DIR}/compiler/engines/manager/opskernel_manager/optimizer_priority.pbtxt ${CMAKE_BINARY_DIR}/tests/st/testcase/plugin/opskernel/
    COMMAND mkdir -p ${CMAKE_BINARY_DIR}/tests/framework/ge_running_env/tests/plugin/opskernel/
    COMMAND cp ${AIR_CODE_DIR}/compiler/engines/manager/opskernel_manager/optimizer_priority.pbtxt ${CMAKE_BINARY_DIR}/tests/framework/ge_running_env/tests/plugin/opskernel/
)


# ---- Target : Graph engine ----
add_library(graphengine STATIC
    ${PARSER_SRCS}
    ${GE_SRCS}
)
add_dependencies(graphengine ge)

target_compile_definitions(graphengine PRIVATE
    $<$<STREQUAL:${ENABLE_OPEN_SRC},True>:ONLY_COMPILE_OPEN_SRC>
    google=ascend_private
    FMK_SUPPORT_DUMP
    FWK_SUPPORT_TRAINING_TRACE
)

target_compile_options(graphengine PRIVATE
    -g --coverage -fprofile-arcs -ftest-coverage
    -Werror=format
)

target_link_libraries(graphengine PUBLIC
    intf_pub
    metadef_headers
    adump_headers
    datagw_headers
    graphengine_inc
    json
    gert
    ${STUB_LIBS}
    metadef_graph
    crypto_static
    aihacb_autofusion_stub
)

# ---- Target : librt2_registry_static.a ----
add_library(rt2_registry_static STATIC
        "${METADEF_DIR}/base/registry/op_impl_registry.cc"
        "${METADEF_DIR}/base/registry/op_ct_impl_registry.cc"
        )

target_compile_definitions(rt2_registry_static PRIVATE
        $<$<STREQUAL:${ENABLE_OPEN_SRC},True>:ONLY_COMPILE_OPEN_SRC>
        FMK_SUPPORT_DUMP
        FUNC_VISIBILITY
        )

target_compile_definitions(rt2_registry_static PUBLIC
        google=ascend_private
        )

target_compile_options(rt2_registry_static PRIVATE ${AIR_COMMON_COMPILE_OPTION})

target_include_directories(rt2_registry_static PRIVATE
        ${AIR_CODE_DIR}/inc
        ${AIR_CODE_DIR}/inc/external
        ${AIR_CODE_DIR}/inc/framework
        )

target_link_libraries(rt2_registry_static PUBLIC
        intf_pub
        metadef_headers
        runtime_headers
        ${AIR_COMMON_LINK_OPTION}
        ${STUB_LIBS}
        ge_metadef_inc
        )

add_dependencies(graphengine local_engine nnengine engine_conf_json optimizer_priority_pbtxt)

stub_module(graph metadef_graph)
stub_module(graph_base metadef_graph)
stub_module(metadef metadef_graph)
stub_module(error_manager metadef_graph)
stub_module(register metadef_graph)
stub_module(exe_graph metadef_graph)
stub_module(lowering metadef_graph)
stub_module(flow_graph metadef_graph)
stub_module(aihac_ir metadef_graph)
stub_module(aihac_symbolizer metadef_graph)
stub_module(aihac_ir_register metadef_graph)
stub_module(metadef_graph_protos_obj metadef_graph)
stub_module(opp_registry metadef_graph)