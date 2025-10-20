# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

message(STATUS "Setting up graph construction test in: ${CMAKE_CURRENT_SOURCE_DIR}")
message(STATUS "Binary directory: ${CMAKE_CURRENT_BINARY_DIR}")

# 1. 包含 generate_es_package 函数
include(${AIR_CODE_DIR}/cmake/generate_es_package.cmake)

# 2. 创建 stub_geir_ops 原型库（测试用）
add_library(stub_geir_ops SHARED
        ${AIR_CODE_DIR}/tests/ut/ge/graph/eager_style_graph_builder/es_generator/stub_geir_ops.cc
        )

target_compile_options(stub_geir_ops PRIVATE ${AIR_COMMON_COMPILE_OPTION})
target_link_libraries(stub_geir_ops
        PRIVATE
        intf_pub
        graph
        graph_base
        error_manager
        c_sec
        )

set_target_properties(stub_geir_ops PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests/ops/op_proto/custom
        )

# 3. 使用 generate_es_package 函数生成 ES API 包
generate_es_package(
        PACKAGE_NAME ut_test
        OPP_PROTO_TARGET stub_geir_ops
        OPP_PROTO_LIB_PATH ${CMAKE_BINARY_DIR}/tests/ops
        OUTPUT_PATH ${CMAKE_CURRENT_BINARY_DIR}/output
)

# 3.1. 为 generate_es_package 生成的动态库添加编译和链接选项
target_compile_options(eager_style_generated_ut_test PRIVATE ${AIR_COMMON_DYNAMIC_COMPILE_OPTION})
target_link_libraries(eager_style_generated_ut_test PUBLIC metadef_headers c_sec intf_pub)

# GCOV 模式下，动态库也需要链接 gcov 库，避免 hidden symbol 错误
if (CMAKE_BUILD_TYPE STREQUAL "GCOV")
    target_link_options(eager_style_generated_ut_test PRIVATE --coverage)
endif ()

# 4. 创建测试可执行文件（链接到 generate_es_package 生成的动态库）
add_executable(ut_graph_construction
        graph_construction_unittest.cc
        )

target_compile_options(ut_graph_construction PRIVATE ${AIR_COMMON_COMPILE_OPTION})
target_link_libraries(ut_graph_construction
        PRIVATE
        GTest::gtest GTest::gtest_main
        es_package_ut_test  # 使用 generate_es_package 生成的动态库封装后的接口库
        graph_base
        graph
        intf_pub
        )
set_target_properties(ut_graph_construction PROPERTIES CXX_STANDARD 17)

