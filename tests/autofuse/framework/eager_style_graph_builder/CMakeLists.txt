# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set(AUTOFUSE_ES_OUTPUT_PATH ${CMAKE_CURRENT_BINARY_DIR}/es_output)

file(GLOB_RECURSE EAGER_GRAPH_BUILDER CONFIGURE_DEPENDS "*.cc")
add_library(eager_graph_builder STATIC ${EAGER_GRAPH_BUILDER})

target_compile_options(eager_graph_builder
    PRIVATE
        -Werror=format
        -Wno-deprecated-declarations
        -Wall -Wfloat-equal
        -Wno-subobject-linkage
)

target_link_libraries(eager_graph_builder PRIVATE
        intf_pub
        slog_headers
        mmpa_headers
        metadef_headers
        c_sec
        graph
        graph_base
        -ldl
)

target_include_directories(eager_graph_builder PRIVATE
        ${AUTOFUSE_ES_OUTPUT_PATH}/include
)

add_library(eager_graph_builder_lib INTERFACE)
target_link_libraries(eager_graph_builder_lib INTERFACE eager_graph_builder)
target_include_directories(eager_graph_builder_lib INTERFACE 
        ${CMAKE_CURRENT_LIST_DIR}
        ${AUTOFUSE_ES_OUTPUT_PATH}/include
)

# 生成 ES 算子 API
if (DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
    
    if (EXISTS "${ASCEND_PATH}/include/ge/cmake/generate_es_package.cmake")
        list(APPEND CMAKE_MODULE_PATH "${ASCEND_PATH}/include/ge/cmake")
        find_package(GenerateEsPackage REQUIRED)
        
        include_directories(
            ${ASCEND_PATH}/include
            ${ASCEND_PATH}/include/graph/
        )
        
        # 复用 tests/framework 的 proto 定义
        get_filename_component(FRAMEWORK_PROTO_DIR 
            "${CMAKE_CURRENT_LIST_DIR}/../../../framework/eager_style_graph_builder/proto" 
            ABSOLUTE)
        
        if(NOT TARGET test_ops_proto AND EXISTS "${FRAMEWORK_PROTO_DIR}/test_ops.cc")
            add_library(test_ops_proto SHARED
                ${FRAMEWORK_PROTO_DIR}/test_ops.cc
            )
            
            target_compile_definitions(test_ops_proto PRIVATE OP_PROTO_LIB)
            target_compile_options(test_ops_proto PRIVATE -fvisibility=hidden)
            target_include_directories(test_ops_proto PRIVATE
                ${FRAMEWORK_PROTO_DIR}
                ${ASCEND_PATH}/include
            )
            
            add_es_library(
                ES_LINKABLE_AND_ALL_TARGET es_test_ops
                OPP_PROTO_TARGET test_ops_proto
                OUTPUT_PATH ${AUTOFUSE_ES_OUTPUT_PATH}
            )
            
            add_dependencies(eager_graph_builder build_es_test_ops)
            target_link_libraries(eager_graph_builder PRIVATE es_test_ops)
        endif()
    endif()
endif()

message(STATUS "[ES Autofuse] eager_graph_builder configured with ES API generation")
