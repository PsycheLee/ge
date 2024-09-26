# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

add_definitions(-DRUN_TEST)

set (CMAKE_CXX_FLAGS "-D_GLIBCXX_USE_CXX11_ABI=0 -D_FORTIFY_SOURCE=2 -fPIC -fstack-protector-all -Wl,-z,relro,-z,now,-z,noexecstack")
set (CMAKE_C_FLAGS   "-D_GLIBCXX_USE_CXX11_ABI=0 -D_FORTIFY_SOURCE=2 -fPIC -fstack-protector-all -Wl,-z,relro,-z,now,-z,noexecstack")

SET(TOP_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../..)

if(DEFINED DEFINE_ASCIR)
file(GLOB SOURCES
    testcase/test_expr/*.cpp
    testcase/solver_pass_gen/general_solver_gen/*.cpp
    testcase/solver_pass_gen/l2_solver_gen/*.cpp
    testcase/solver_pass_gen/l0_solver_gen/*.cpp
    testcase/solver_pass/l0_solver/*.cpp
    testcase/solver_pass/l2_solver/*.cpp
    testcase/solver_pass/general_solver/*.cpp
    testcase/solver_pass_manager/*.cpp
    testcase/code_printer/*.cpp
    testcase/att_generator_unittest.cpp
    testcase/gen_model_info/api_perf_register/*.cpp
    testcase/gen_model_info/expr_gen/*.cpp
    testcase/gen_model_info/parser/*.cpp
    testcase/gen_model_info/pass/*.cpp
    testcase/gen_model_info/*.cpp
    #testcase/ascir/*.cpp
    )
else()
file(GLOB SOURCES
    testcase/test_expr/*.cpp
    testcase/solver_pass_gen/general_solver_gen/*.cpp
    testcase/solver_pass_gen/l2_solver_gen/*.cpp
    testcase/solver_pass_gen/l0_solver_gen/*.cpp
    testcase/solver_pass/l0_solver/*.cpp
    testcase/solver_pass/l2_solver/*.cpp
    testcase/solver_pass/general_solver/*.cpp
    testcase/solver_pass_manager/*.cpp
    testcase/code_printer/*.cpp
    testcase/att_generator_unittest.cpp
    )
endif()

add_executable(att_ut
        ${SOURCES}
        )

set(ASCEND_ROOT $ENV{ASCEND_AICPU_PATH}) # e.g. /usr/local/Ascend/ascend-toolkit/latest
set(ASCEND_OPENSDK $ENV{ASCEND_CUSTOM_PATH}/opensdk/opensdk) # e.g. /usr/local/Ascend/latest/opensdk/opensdk
set(CMAKE_FIND_ROOT_PATH
        ${ASCEND_OPENSDK}/cmake
        ${ASCEND_OPENSDK}/gtest
        ${ASCEND_OPENSDK}/json)

find_package(slog)

target_include_directories(att_ut PRIVATE
        ${TOP_DIR}
        ${TOP_DIR}/base
        ${TOP_DIR}/util
        ${TOP_DIR}/common_utils
        ${TOP_DIR}/generator
        ${TOP_DIR}/generator/preprocess
        ${TOP_DIR}/generator/solver_pass_gen
        ${TOP_DIR}/test/ut/testcase
        ${TOP_DIR}/ascir
        ${TOP_DIR}/ascir/generator
        ${TOP_DIR}/gen_model_info
        testcase/gen_model_info
        ${TOP_DIR}/base/metadef/inc/external
        ${TOP_DIR}/base/metadef/inc/graph
        ${TOP_DIR}/base/metadef/inc
        ${TOP_DIR}/base/metadef/inc/graph/utils
        ${TOP_DIR}/base/metadef/graph
        ${TOP_DIR}/base/metadef
        ${INSTALL_BASE_DIR}/../../x86_64-linux/include
        )

target_compile_options(att_ut PRIVATE
        -g --coverage -fprofile-arcs -ftest-coverage
        -fPIC
        -fno-common
        -Wextra
        -Wfloat-equal
        -fpermissive
        )
add_compile_options(-std=c++14)

target_link_options(att_ut PRIVATE
        -rdynamic
        -Wl,-Bsymbolic
        -Wl,--exclude-libs,All
        -L ${INSTALL_BASE_DIR}/lib
        )

if(DEFINED DEFINE_ASCIR)
target_link_libraries(att_ut PRIVATE
        GTest::gtest GTest::gmock GTest::gtest_main -lgcov
        att
        ascend_ir
        ascir
        ascir_builtin_ops
        symengine
        Boost::boost
        register
        graph graph_base gert
        exe_graph
        json
        )
else()
target_link_libraries(att_ut PRIVATE
        GTest::gtest GTest::gmock GTest::gtest_main -lgcov
        att
        symengine
        Boost::boost
        json
        )
endif()
