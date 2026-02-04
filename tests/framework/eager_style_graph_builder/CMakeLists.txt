# -----------------------------------------------------------------------------------------------------------	 
 # Copyright (c) 2026 Huawei Technologies Co., Ltd.	 
 # This program is free software, you can redistribute it and/or modify it under the terms and conditions of 	 
 # CANN Open Software License Agreement Version 2.0 (the "License").	 
 # Please refer to the License for details. You may not use this file except in compliance with the License.	 
 # THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 	 
 # INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.	 
 # See LICENSE in the root of the software repository for the full text of the License.	 
 # -----------------------------------------------------------------------------------------------------------

if(EAGER_STYLE_GRAPH_BUILDER_PROCESSED)
    return()
endif()
set(EAGER_STYLE_GRAPH_BUILDER_PROCESSED TRUE CACHE INTERNAL "Flag to prevent multiple processing of eager_style_graph_builder")

set(CMAKE_CURRENT_BINARY_DIR ${PROJECT_SOURCE_DIR}/tests/framework/eager_style_graph_builder/build)
set(ES_OUTPUT_PATH ${CMAKE_CURRENT_BINARY_DIR}/es_output)

file(GLOB_RECURSE EAGER_GRAPH_BUILDER CONFIGURE_DEPENDS "*.cc")
list(FILTER EAGER_GRAPH_BUILDER EXCLUDE REGEX ".*all_ops\\.cc$")
add_library(eager_graph_builder STATIC ${EAGER_GRAPH_BUILDER})

target_compile_options(eager_graph_builder PRIVATE ${AIR_COMMON_COMPILE_OPTION})

target_link_libraries(eager_graph_builder PRIVATE
        intf_pub
        cce_headers
        slog_headers
        mmpa_headers
        metadef_headers
        c_sec
        graph
        graph_base
        $<$<NOT:$<STREQUAL:${TARGET_SYSTEM_NAME},Android>>:-lrt>
        -ldl
)

# 添加生成的 ES 算子头文件路径
target_include_directories(eager_graph_builder PRIVATE
        ${ES_OUTPUT_PATH}/include
)

add_library(eager_graph_builder_lib INTERFACE)
target_link_libraries(eager_graph_builder_lib INTERFACE eager_graph_builder)
target_include_directories(eager_graph_builder_lib INTERFACE 
        ${CMAKE_CURRENT_LIST_DIR}
        ${ES_OUTPUT_PATH}/include
)

message(STATUS "[ES Test Ops] Generating ES API for test framework")

# 检查 ASCEND_HOME_PATH 环境变量
if (NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(WARNING "[ES Test Ops] ASCEND_HOME_PATH not set, skipping ES API generation")
    return()
endif()

set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
message(STATUS "[ES Test Ops] ASCEND_PATH: ${ASCEND_PATH}")

# 引入 generate_es_package.cmake
if (EXISTS "${ASCEND_PATH}/include/ge/cmake/generate_es_package.cmake")
    list(APPEND CMAKE_MODULE_PATH "${ASCEND_PATH}/include/ge/cmake")
    find_package(GenerateEsPackage REQUIRED)
    message(STATUS "[ES Test Ops] Using GenerateEsPackage from run package")
else()
    message(FATAL_ERROR "[ES Test Ops] Cannot find generate_es_package.cmake. Please ensure:\n"
            "  Run package is installed and ASCEND_HOME_PATH is set correctly")
endif()

include_directories(
    ${ASCEND_PATH}/include
    ${ASCEND_PATH}/include/graph/
)

# 生成测试算子API
add_library(test_ops_proto SHARED
    ${CMAKE_CURRENT_LIST_DIR}/proto/test_ops.cc
)

target_compile_definitions(test_ops_proto PRIVATE OP_PROTO_LIB)
target_compile_options(test_ops_proto PRIVATE
    -fvisibility=hidden
)

target_include_directories(test_ops_proto PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/proto
    ${ASCEND_PATH}/include
)

if(ENABLE_CROSS_COMPILE)
    target_link_directories(test_ops_proto PRIVATE
        ${CMAKE_COMPILE_COMPILER_LIBRARY}
        ${CMAKE_COMPILE_RUNTIME_LIBRARY}
    )
endif()

# 调用 add_es_library 生成测试算子ES API
add_es_library(
    ES_LINKABLE_AND_ALL_TARGET es_test_ops
    OPP_PROTO_TARGET test_ops_proto
    OUTPUT_PATH ${ES_OUTPUT_PATH}
)

# 添加对生成的 ES 算子库的依赖
add_dependencies(eager_graph_builder build_es_test_ops)
target_link_libraries(eager_graph_builder PRIVATE es_test_ops)

message(STATUS "[ES Test Ops] Configuration completed. ES APIs will be generated in build directory")
