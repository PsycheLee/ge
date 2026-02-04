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

file(GLOB_RECURSE AUTOFUSE_EAGER_GRAPH_BUILDER_SRCS CONFIGURE_DEPENDS "*.cc")
add_library(autofuse_eager_graph_builder STATIC ${AUTOFUSE_EAGER_GRAPH_BUILDER_SRCS})

target_compile_options(autofuse_eager_graph_builder
    PRIVATE
        -Werror=format
        -Wno-deprecated-declarations
        -Wall -Wfloat-equal
        -Wno-subobject-linkage
)

target_link_libraries(autofuse_eager_graph_builder PRIVATE
        intf_pub
        slog_headers
        mmpa_headers
        metadef_headers
        c_sec
        graph
        graph_base
        -ldl
)

target_include_directories(autofuse_eager_graph_builder PRIVATE
        ${AUTOFUSE_ES_OUTPUT_PATH}/include
)

add_library(autofuse_eager_graph_builder_lib INTERFACE)
target_link_libraries(autofuse_eager_graph_builder_lib INTERFACE autofuse_eager_graph_builder)
target_include_directories(autofuse_eager_graph_builder_lib INTERFACE 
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
        
        if(NOT TARGET autofuse_test_ops_proto AND EXISTS "${FRAMEWORK_PROTO_DIR}/test_ops.cc")
            add_library(autofuse_test_ops_proto SHARED
                ${FRAMEWORK_PROTO_DIR}/test_ops.cc
            )

            target_compile_definitions(autofuse_test_ops_proto PRIVATE OP_PROTO_LIB)
            target_compile_options(autofuse_test_ops_proto PRIVATE -fvisibility=hidden)
            target_include_directories(autofuse_test_ops_proto PRIVATE
                ${FRAMEWORK_PROTO_DIR}
                ${ASCEND_PATH}/include
            )

            if (DEFINED FIRST_ES_LINKABLE_AND_ALL_TARGET AND NOT TARGET ${FIRST_ES_LINKABLE_AND_ALL_TARGET})
                message(STATUS "[ES Autofuse] Clearing stale FIRST_ES_LINKABLE_AND_ALL_TARGET cache")
                unset(FIRST_ES_LINKABLE_AND_ALL_TARGET CACHE)
            endif()

            add_es_library(
                ES_LINKABLE_AND_ALL_TARGET autofuse_es_test_ops
                OPP_PROTO_TARGET autofuse_test_ops_proto
                OUTPUT_PATH ${AUTOFUSE_ES_OUTPUT_PATH}
            )
            
            add_dependencies(autofuse_eager_graph_builder build_autofuse_es_test_ops)
            target_link_libraries(autofuse_eager_graph_builder PRIVATE autofuse_es_test_ops)
        endif()
    endif()
endif()

message(STATUS "[ES Autofuse] autofuse_eager_graph_builder configured with ES API generation")
