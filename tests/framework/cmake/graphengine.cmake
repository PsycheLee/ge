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
    "${METADEF_DIR}/proto/dflow.proto"
    "${METADEF_DIR}/proto/flow_model.proto"
    "${METADEF_DIR}/proto/attr_group_base.proto"
    "${METADEF_DIR}/proto/ascendc_attr_group.proto"
    "${AIR_CODE_DIR}/base/pne/data_flow/proto/udf_attr.proto"
    "${AIR_CODE_DIR}/base/pne/data_flow/proto/udf_def.proto"
)

protobuf_generate(ge PROTO_SRCS PROTO_HDRS ${PROTO_LIST} "--proto_path=${METADEF_DIR}/proto" TARGET)

# ---- File glob by group ----
file(GLOB_RECURSE METADEF_SRCS CONFIGURE_DEPENDS
    "${METADEF_DIR}/graph/*.cc"
    "${METADEF_DIR}/exe_graph/*.cc"
    "${METADEF_DIR}/register/*.cc"
    "${METADEF_DIR}/register/op_tiling/*.cc"
    "${METADEF_DIR}/register/*.cpp"
    "${METADEF_DIR}/ops/*.cc"
    "${METADEF_DIR}/third_party/transformer/src/*.cc"
)

list(REMOVE_ITEM METADEF_SRCS
    "${METADEF_DIR}/graph/ascend_ir/utils/ascendir_dump_utils.cc"
    "${METADEF_DIR}/graph/ascend_ir/utils/axis_utils.cc"
    "${METADEF_DIR}/graph/ascend_ir/utils/cg_utils.cc"
    "${METADEF_DIR}/graph/ascend_ir/utils/dtype_transform_utils.cc"
    "${METADEF_DIR}/graph/ascend_ir/utils/mem_utils.cc"
    "${METADEF_DIR}/graph/ascend_ir/core/ascend_ir.cc"
    "${METADEF_DIR}/graph/ascend_ir/generator/ascir_ops_generator_main.cc"
    "${METADEF_DIR}/graph/ascend_ir/generator/ascir_register.cc"
    "${METADEF_DIR}/graph/ascend_ir/generator/ascir_registry.cc"
    "${METADEF_DIR}/graph/ascend_ir/generator/generator.cc"
    "${METADEF_DIR}/graph/expression/expression.cc"
    "${METADEF_DIR}/graph/expression/expression_impl.cc"
    "${METADEF_DIR}/graph/expression/expr_parser.cc"
)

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
    "${AIR_CODE_DIR}/compiler/local_engine/*.cc"
)

list(REMOVE_ITEM LOCAL_ENGINE_SRC
    "${AIR_CODE_DIR}/compiler/local_engine/engine/host_cpu_engine.cc"
)

file(GLOB_RECURSE NN_ENGINE_SRC CONFIGURE_DEPENDS
    "${AIR_CODE_DIR}/compiler/plugin/engine/*.cc"
)

file(GLOB_RECURSE OFFLINE_SRC CONFIGURE_DEPENDS
    "${AIR_CODE_DIR}/compiler/offline/*.cc"
)

file(GLOB_RECURSE GE_SRCS CONFIGURE_DEPENDS
    "${AIR_CODE_DIR}/base/common/*.cc"
    "${AIR_CODE_DIR}/base/slice/*.cc"
    "${AIR_CODE_DIR}/base/formats/*.cc"
    "${AIR_CODE_DIR}/base/graph/*.cc"
    "${AIR_CODE_DIR}/base/pne/manager/*.cc"
    "${AIR_CODE_DIR}/base/pne/model/*.cc"
    "${AIR_CODE_DIR}/base/exec_runtime/*.cc"
    "${AIR_CODE_DIR}/base/local_engine/engine/*.cc"
    "${AIR_CODE_DIR}/compiler/analyzer/*.cc"
    "${AIR_CODE_DIR}/compiler/engine_manager/*.cc"
    "${AIR_CODE_DIR}/compiler/local_engine/*.cc"
    "${AIR_CODE_DIR}/compiler/opt_info/*.cc"
    "${AIR_CODE_DIR}/compiler/generator/*.cc"
    "${AIR_CODE_DIR}/compiler/graph/*.cc"
    "${AIR_CODE_DIR}/compiler/host_kernels/*.cc"
    "${AIR_CODE_DIR}/compiler/inc/*.cc"
    "${AIR_CODE_DIR}/compiler/init/*.cc"
    "${AIR_CODE_DIR}/compiler/ir_build/*.cc"
    "${AIR_CODE_DIR}/compiler/offline/*.cc"
    "${AIR_CODE_DIR}/compiler/opskernel_manager/*.cc"
    "${AIR_CODE_DIR}/compiler/plugin/*.cc"
    "${AIR_CODE_DIR}/compiler/pne/model/*.cc"
    "${AIR_CODE_DIR}/compiler/pne/npu/*.cc"
    "${AIR_CODE_DIR}/compiler/pne/cpu/*.cc"
    "${AIR_CODE_DIR}/compiler/pne/data_flow_graph/*.cc"
    "${AIR_CODE_DIR}/compiler/pne/ps/*.cc"
    "${AIR_CODE_DIR}/compiler/pne/udf/udf_attr_utils.cc"
    "${AIR_CODE_DIR}/tests/depends/helper_runtime/src/system_utils_stub.cc"
    "${AIR_CODE_DIR}/compiler/pne/udf/udf_model_builder.cc"
    "${AIR_CODE_DIR}/compiler/pne/udf/udf_model.cc"
    "${AIR_CODE_DIR}/compiler/pne/udf/udf_optimizer.cc"
    "${AIR_CODE_DIR}/compiler/pne/udf/udf_process_node_engine.cc"
    "${AIR_CODE_DIR}/compiler/pne/partition/*.cc"
    "${AIR_CODE_DIR}/compiler/pne/passes/*.cc"
    "${AIR_CODE_DIR}/runtime/v1/*.cc"
    "${AIR_CODE_DIR}/runner/*.cc"
)

file(GLOB_RECURSE GE_SUB_ENGINE_SRCS CONFIGURE_DEPENDS
    "${AIR_CODE_DIR}/compiler/local_engine/engine/host_cpu_engine.cc"
)

list(REMOVE_ITEM GE_SRCS
    ${NN_ENGINE_SRC}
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
    )

target_link_libraries(metadef_graph PUBLIC
        intf_pub
        metadef_headers
        runtime_headers
        ${AIR_COMMON_LINK_OPTION}
        ${STUB_LIBS}
        ge_metadef_inc
        -lrt -ldl -lpthread -lgcov
        )


# ---- Target : Local engine ----

add_library(local_engine SHARED
    ${LOCAL_ENGINE_SRC}
)
add_dependencies(local_engine ge)

target_include_directories(local_engine PUBLIC
    "${AIR_CODE_DIR}/compiler/local_engine"
)

target_compile_definitions(local_engine PRIVATE
    google=ascend_private
)

target_compile_options(local_engine PRIVATE
    -g --coverage -fprofile-arcs -ftest-coverage
    -Werror=format
)

target_link_libraries(local_engine PUBLIC
    intf_pub
    metadef_headers
    runtime_headers
    ${STUB_LIBS}
    graphengine_inc
    -lrt -ldl -lpthread -lgcov
)

set_target_properties(local_engine PROPERTIES
    OUTPUT_NAME ge_local_engine
)

set_target_properties(local_engine PROPERTIES CXX_STANDARD 11)

# ---- Target : engine plugin----
#
add_library(nnengine SHARED
    ${NN_ENGINE_SRC}
)

target_include_directories(nnengine PUBLIC
    "${AIR_CODE_DIR}/compiler/plugin/engine"
)

target_compile_definitions(nnengine PRIVATE
    google=ascend_private
)

target_compile_options(nnengine PRIVATE
    -g --coverage -fprofile-arcs -ftest-coverage
    -Werror=format
)

target_link_libraries(nnengine PUBLIC
    intf_pub
    metadef_headers
    ${STUB_LIBS}
    graphengine_inc
    -lrt -ldl -lpthread -lgcov
)

set_target_properties(nnengine PROPERTIES CXX_STANDARD 11)

#   Targe: engine_conf
add_custom_target(
    engine_conf_json ALL
    DEPENDS ${CMAKE_BINARY_DIR}/engine_conf.json
)

add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/engine_conf.json
    COMMAND cp ${AIR_CODE_DIR}/compiler/engine_manager/engine_conf.json ${CMAKE_BINARY_DIR}/
)

#   Targe: optimizer priority
add_custom_target(
    optimizer_priority_pbtxt ALL
    DEPENDS ${CMAKE_BINARY_DIR}/tests/st/testcase/plugin/opskernel/optimizer_priority.pbtxt
)

add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/tests/st/testcase/plugin/opskernel/optimizer_priority.pbtxt
    COMMAND mkdir -p ${CMAKE_BINARY_DIR}/tests/st/testcase/plugin/opskernel/
    COMMAND cp ${AIR_CODE_DIR}/compiler/opskernel_manager/optimizer_priority.pbtxt ${CMAKE_BINARY_DIR}/tests/st/testcase/plugin/opskernel/
    COMMAND mkdir -p ${CMAKE_BINARY_DIR}/tests/framework/ge_running_env/tests/plugin/opskernel/
    COMMAND cp ${AIR_CODE_DIR}/compiler/opskernel_manager/optimizer_priority.pbtxt ${CMAKE_BINARY_DIR}/tests/framework/ge_running_env/tests/plugin/opskernel/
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
)

# ---- Target : librt2_registry_static.a ----
add_library(rt2_registry_static STATIC
        "${METADEF_DIR}/register/op_impl_registry.cc"
        "${METADEF_DIR}/register/op_ct_impl_registry.cc"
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
        -lrt -ldl -lpthread -lgcov
        )

set_target_properties(graphengine PROPERTIES CXX_STANDARD 11)
add_dependencies(graphengine local_engine nnengine engine_conf_json optimizer_priority_pbtxt)

stub_module(graph metadef_graph)
stub_module(graph_base metadef_graph)
stub_module(error_manager metadef_graph)
stub_module(register metadef_graph)
stub_module(exe_graph metadef_graph)
stub_module(lowering metadef_graph)
stub_module(flow_graph metadef_graph)
