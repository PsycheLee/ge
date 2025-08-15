# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

set(CMAKE_CXX_STANDARD 17)
include(${METADEF_DIR}/graph/ascendc_ir/generator/external_generator.cmake)
file(GLOB_RECURSE ASC_SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        "src/*.cc"
        "${AIR_CODE_DIR}/base/ascgen-dev/autofuse/*.cpp"
        "${AIR_CODE_DIR}/base/ascgen-dev/autofuse/lowering/*.cpp"
        "${AIR_CODE_DIR}/base/ascgen-dev/autofuse/can_fuse/*.cpp"
        "${AIR_CODE_DIR}/base/ascgen-dev/autofuse/post_process/*.cpp"
        "${AIR_CODE_DIR}/base/ascgen-dev/autofuse/utils/*.cpp"
        )

add_executable(ascir_ops_header_generator
        ${METADEF_DIR}/graph/ascendc_ir/generator/ascir_ops_generator_main.cc
        ${METADEF_DIR}/graph/ascendc_ir/generator/generator.cc
        )
target_include_directories(ascir_ops_header_generator PUBLIC
        ${ASCEND_INSTALL_PATH}/include/experiment
        ${METADEF_DIR}/inc/external
        ${C_SEC_INCLUDE}
        ${METADEF_DIR}/graph
        ${METADEF_DIR}/inc
        ${METADEF_DIR}/inc/graph
        )
target_link_libraries(ascir_ops_header_generator PRIVATE
        -Wl,--no-as-needed
        $<$<NOT:$<STREQUAL:${TARGET_SYSTEM_NAME},Android>>:-lrt>
        -ldl
        aihac_ir_register
        PUBLIC
        metadef_headers)

file(GLOB ASCIR_SOURCES
        "${AIR_CODE_DIR}/base/ascgen-dev/ascir/generator/v1/ascir_builtin_ops.cpp"
        "${AIR_CODE_DIR}/base/ascgen-dev/ascir/generator/v2/ascir_builtin_ops.cpp"
        "${AIR_CODE_DIR}/base/ascgen-dev/ascir/reg_func/*.cpp")

add_library(ascir_builtin_ops_stub SHARED ${ASCIR_SOURCES})
target_include_directories(ascir_builtin_ops_stub PUBLIC
        ${AIR_CODE_DIR}/base/ascgen-dev/ascir/reg_func/default_reg_func.h
        ${METADEF_DIR}/inc
        ${METADEF_DIR}/inc/graph
        ${METADEF_DIR}/inc/graph/ascendc_ir
        ${METADEF_DIR}/inc/graph/ascendc_ir/ascendc_ir_core
        ${METADEF_DIR}/inc/external
        ${METADEF_DIR}/graph
        ${METADEF_DIR}/graph/ascendc_ir/generator
        ${C_SEC_INCLUDE}
        ${CMAKE_BINARY_DIR}/proto/ge/
        ${CMAKE_BINARY_DIR}/proto/graphengine_protos
        ${ASCEND_3RD_LIB_PATH}/protoc/include
        )
add_dependencies(ascir_builtin_ops_stub metadef_graph_protos_obj ascir_ops_header_generator)

target_link_options(ascir_builtin_ops_stub PRIVATE
        -rdynamic
        -Wl,-Bsymbolic
        -Wl,--exclude-libs,All
        )

target_link_libraries(ascir_builtin_ops_stub PUBLIC aihac_ir_register ascend_protobuf)

set(ops_header_dir ${CMAKE_CURRENT_BINARY_DIR})
ascir_generate(ascir_builtin_ops_stub
        ${ops_header_dir}
        ${CMAKE_BINARY_DIR}/tests/depends/aihacb_autofusion/libascir_builtin_ops_stub.so
        ${ops_header_dir}/ascir_ops.h)

add_library(aihacb_autofusion_stub SHARED
        ${ASC_SRC_FILES}
        ${ops_header_dir}/ascir_ops.h
        )

add_dependencies(aihacb_autofusion_stub metadef_graph ascir_builtin_ops_stub)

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
        ${AIR_CODE_DIR}/base/ascgen-dev/att/
        ${AIR_CODE_DIR}/base/ascgen-dev/ascir/meta
        ${CMAKE_BINARY_DIR}/proto/metadef_protos
        ${CMAKE_BINARY_DIR}/proto/graphengine_protos
        ${ops_header_dir}
        ${ASCEND_INSTALL_PATH}/include/experiment/runtime
        ${ASCEND_INSTALL_PATH}/include/experiment/msprof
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