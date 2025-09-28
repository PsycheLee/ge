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

# 1. 创建输出目录
file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/generated_ops)

# 2. 创建stub_geir_ops的so库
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

# 3. 在构建目录创建占位源文件
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/generated_ops/placeholder.cpp
        "// Placeholder file - will be replaced during build\n"
        "void placeholder_function() {}\n")

# 4. 使用 file(GLOB) 获取文件列表（但使用 CONFIGURE_DEPENDS 特性）
file(GLOB GENERATED_CPP_FILES CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_BINARY_DIR}/generated_ops/*.cpp"
        )

# 5. 定义代码生成命令
add_custom_command(
        OUTPUT
        ${CMAKE_CURRENT_BINARY_DIR}/generated_ops/generated_code.flag
        COMMAND ${CMAKE_COMMAND} -E remove -f ${CMAKE_CURRENT_BINARY_DIR}/generated_ops/*.cpp
        COMMAND ${CMAKE_COMMAND} -E env ASCEND_OPP_PATH=${CMAKE_BINARY_DIR}/tests/ops $<TARGET_FILE:gen_esb> --output_dir=${CMAKE_CURRENT_BINARY_DIR}/generated_ops
        COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/generated_ops/generated_code.flag
        DEPENDS gen_esb stub_geir_ops
        COMMENT "Generating eager style graph builder code..."
        VERBATIM
)

# 6. 创建自定义目标触发代码生成
add_custom_target(generate_esb_code ALL
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/generated_ops/generated_code.flag
        )

# 7. 创建静态库目标（包括占位文件和所有生成的文件）
add_library(esb_generated_static STATIC
        ${CMAKE_CURRENT_BINARY_DIR}/generated_ops/placeholder.cpp
        ${GENERATED_CPP_FILES}
        )
add_library(eager_style_generated SHARED
        ${CMAKE_CURRENT_BINARY_DIR}/generated_ops/placeholder.cpp
        ${GENERATED_CPP_FILES})
# 8. 标记生成的文件属性
set_source_files_properties(${GENERATED_CPP_FILES}
        PROPERTIES
        GENERATED TRUE
        )

# 9. 确保在生成代码后再构建库
add_dependencies(esb_generated_static generate_esb_code)
add_dependencies(eager_style_generated generate_esb_code)

target_compile_options(esb_generated_static PRIVATE ${AIR_COMMON_COMPILE_OPTION})
target_include_directories(esb_generated_static PUBLIC
        ${CMAKE_CURRENT_BINARY_DIR}/generated_ops
        )

target_link_libraries(esb_generated_static
        PUBLIC
        eager_style_graph_builder_base_static
        metadef_headers
        c_sec
        intf_pub
        )
target_compile_options(eager_style_generated PRIVATE ${AIR_COMMON_DYNAMIC_COMPILE_OPTION})
target_include_directories(eager_style_generated PUBLIC
        ${CMAKE_CURRENT_BINARY_DIR}/generated_ops
        )

target_link_libraries(eager_style_generated
        PUBLIC
        eager_style_graph_builder_base
        metadef_headers
        c_sec
        intf_pub
        )
# 10. 创建测试可执行文件
add_executable(ut_graph_construction
        graph_construction_unittest.cc
        )

target_compile_options(ut_graph_construction PRIVATE ${AIR_COMMON_COMPILE_OPTION})
target_link_libraries(ut_graph_construction
        PRIVATE
        GTest::gtest GTest::gtest_main
        -Wl,--whole-archive
        esb_generated_static # 导出全部符号，一个目的是为了让操作符重载的弱符号实现被此静态库中的强符号替换
        -Wl,--no-whole-archive
        graph_base
        graph
        intf_pub
        )
set_target_properties(ut_graph_construction PROPERTIES CXX_STANDARD 17)

# 11. 确保测试可执行文件在静态库之后构建
add_dependencies(ut_graph_construction esb_generated_static)

# 12. 确保占位文件在生成代码后更新（触发重新编译）
add_custom_command(
        TARGET generate_esb_code
        POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/generated_ops/placeholder.cpp
        COMMENT "Updating placeholder file timestamp"
)