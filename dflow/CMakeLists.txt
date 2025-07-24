# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

if(NOT TARGET flow_graph AND NOT ENABLE_TEST)
    set(DATA_FLOW_PROTO_LIST
            "${METADEF_DIR}/proto/ge_ir.proto"
            "proto/dflow.proto"
    )
    protobuf_generate(data_flow_protos DATA_FLOW_PROTO_SRCS DATA_FLOW_PROTO_HDRS ${DATA_FLOW_PROTO_LIST} "--proto_path=${METADEF_DIR}/proto" TARGET)
    set(FLOW_GRAPH_PROTO_SRCS
            "${CMAKE_BINARY_DIR}/proto/data_flow_protos/proto/dflow.pb.cc"
    )
    add_library(flow_graph_protos_obj OBJECT ${FLOW_GRAPH_PROTO_SRCS})
    add_dependencies(flow_graph_protos_obj data_flow_protos)
    target_compile_definitions(flow_graph_protos_obj PRIVATE
            google=ascend_private
    )
    target_link_libraries(flow_graph_protos_obj PRIVATE ascend_protobuf intf_pub)
    target_compile_options(flow_graph_protos_obj PRIVATE
            $<$<STREQUAL:${TARGET_SYSTEM_NAME},Linux>:-O2 -fPIC -Wextra -Wfloat-equal>
            $<$<OR:$<STREQUAL:${PRODUCT_SIDE},host>,$<STREQUAL:${ENABLE_OPEN_SRC},True>>:-fexceptions>
            $<$<OR:$<STREQUAL:${TARGET_SYSTEM_NAME},Linux>,$<STREQUAL:${TARGET_SYSTEM_NAME},Android>>: -fno-common -Wextra -Wfloat-equal>
            $<$<AND:$<STREQUAL:${TARGET_SYSTEM_NAME},Windows>,$<STREQUAL:${CMAKE_CONFIGURATION_TYPES},Debug>>:/MTd>
            $<$<AND:$<STREQUAL:${TARGET_SYSTEM_NAME},Windows>,$<STREQUAL:${CMAKE_CONFIGURATION_TYPES},Release>>:/MT>
    )
    set(DATA_FLOW_GRAPH_SOURCE_LIST
            "flow_graph/flow_attr_util.cc"
            "flow_graph/flow_graph.cc"
            "flow_graph/process_point.cc"
            "flow_graph/data_flow_attr_define.cc"
    )
    ######### libflow_graph.so #############
    add_library(flow_graph SHARED
            ${DATA_FLOW_GRAPH_SOURCE_LIST}
            $<TARGET_OBJECTS:flow_graph_protos_obj>
    )

    target_compile_options(flow_graph PRIVATE
            $<$<OR:$<STREQUAL:${PRODUCT_SIDE},host>,$<STREQUAL:${ENABLE_OPEN_SRC},True>>:-fexceptions>
            $<$<OR:$<STREQUAL:${TARGET_SYSTEM_NAME},Linux>,$<STREQUAL:${TARGET_SYSTEM_NAME},Android>>: -fno-common -Wextra -Wfloat-equal -Wno-array-bounds>
            $<$<AND:$<STREQUAL:${TARGET_SYSTEM_NAME},Windows>,$<STREQUAL:${CMAKE_CONFIGURATION_TYPES},Debug>>:/MTd>
            $<$<AND:$<STREQUAL:${TARGET_SYSTEM_NAME},Windows>,$<STREQUAL:${CMAKE_CONFIGURATION_TYPES},Release>>:/MT>)

    target_compile_definitions(flow_graph PRIVATE
            $<$<OR:$<STREQUAL:${PRODUCT_SIDE},host>,$<STREQUAL:${ENABLE_OPEN_SRC},True>>:FMK_SUPPORT_DUMP>
            $<$<STREQUAL:${ENABLE_OPEN_SRC},True>:ONLY_COMPILE_OPEN_SRC>
            google=ascend_private
            $<IF:$<STREQUAL:${TARGET_SYSTEM_NAME},Windows>,OS_TYPE=WIN,OS_TYPE=0>
            $<$<STREQUAL:${TARGET_SYSTEM_NAME},Windows>:SECUREC_USING_STD_SECURE_LIB=0 NOMINMAX>
    )

    target_include_directories(flow_graph PRIVATE
            ${CMAKE_CURRENT_LIST_DIR}
            ${AIR_CODE_DIR}/inc/external
            ${CMAKE_BINARY_DIR}
            ${CMAKE_BINARY_DIR}/proto/data_flow_protos
    )

    target_link_options(flow_graph PRIVATE
            -Wl,-Bsymbolic
    )

    target_link_libraries(flow_graph
            PRIVATE
            intf_pub
            static_mmpa
            -Wl,--no-as-needed
            graph_base
            graph
            c_sec
            slog
            json
            -Wl,--as-needed
            $<$<NOT:$<STREQUAL:${TARGET_SYSTEM_NAME},Android>>:-lrt>
            -ldl
            PUBLIC
            metadef_headers
    )

    target_link_libraries(flow_graph PRIVATE ascend_protobuf error_manager)
    target_compile_options(flow_graph PRIVATE -O2)

    install(TARGETS flow_graph
            EXPORT dflow-targets
            LIBRARY DESTINATION ${INSTALL_LIBRARY_DIR} OPTIONAL COMPONENT opensdk
            ARCHIVE DESTINATION ${INSTALL_LIBRARY_DIR} OPTIONAL COMPONENT opensdk
            RUNTIME DESTINATION ${INSTALL_RUNTIME_DIR} OPTIONAL COMPONENT opensdk
    )

    if (PACKAGE STREQUAL "opensdk")
        install(EXPORT dflow-targets DESTINATION ${INSTALL_CONFIG_DIR}
                FILE dflow-targets.cmake COMPONENT opensdk EXCLUDE_FROM_ALL
        )
        set(PKG_NAME dflow)
        configure_package_config_file(${TOP_DIR}/cmake/config/pkg_config_template.cmake.in
                ${CMAKE_CURRENT_BINARY_DIR}/dflow-config.cmake
                INSTALL_DESTINATION ${INSTALL_CONFIG_DIR}
                PATH_VARS INSTALL_BASE_DIR INSTALL_INCLUDE_DIR INSTALL_LIBRARY_DIR INSTALL_RUNTIME_DIR INSTALL_CONFIG_DIR
                INSTALL_PREFIX ${CMAKE_INSTALL_PREFIX}
        )
        unset(PKG_NAME)
        install(FILES ${CMAKE_CURRENT_BINARY_DIR}/dflow-config.cmake
                DESTINATION ${INSTALL_CONFIG_DIR} COMPONENT opensdk EXCLUDE_FROM_ALL
        )
    endif()
endif()

add_subdirectory(deployer)
add_subdirectory(compiler)
add_subdirectory(base)