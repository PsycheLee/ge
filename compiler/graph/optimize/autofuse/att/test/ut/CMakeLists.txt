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

file(GLOB SOURCES
    testcase/dtree/*.cpp
    testcase/test_expr/*.cpp
    testcase/solver_pass_gen/general_solver_gen/*.cpp
    testcase/solver_pass_gen/l2_solver_gen/*.cpp
    testcase/solver_pass_gen/l0_solver_gen/*.cpp
    testcase/solver_pass_gen/axes_reorder_gen/*.cpp
    testcase/solver_pass/l0_solver/*.cpp
    testcase/solver_pass/l2_solver/*.cpp
    testcase/solver_pass/general_solver/*.cpp
    testcase/solver_pass_manager/*.cpp
    testcase/util/*.cpp
    testcase/att_generator_unittest.cpp
    testcase/gen_model_info/api_perf_register/*.cpp
    testcase/gen_model_info/expr_gen/*.cpp
    testcase/gen_model_info/parser/*.cpp
    testcase/gen_model_info/pass/*.cpp
    testcase/gen_model_info/*.cpp
    testcase/ascir/*.cpp
    testcase/check_input/*.cpp
    testcase/matmul/*.cpp
    testcase/decision_tree/*.cpp
    )

add_executable(att_ut
        ${SOURCES}
        )

target_link_directories(att_ut PRIVATE ${ASCEND_INSTALL_LIB_PATH})

target_include_directories(att_ut PRIVATE
        ${TOP_DIR}
        ${TOP_DIR}/../common
        ${TOP_DIR}/base
        ${TOP_DIR}/util
        ${TOP_DIR}/common_utils
        ${TOP_DIR}/generator
        ${TOP_DIR}/generator/decision_tree
        ${TOP_DIR}/generator/preprocess
        ${TOP_DIR}/generator/solver_pass_gen
        ${TOP_DIR}/generator/decision_tree
        ${TOP_DIR}/test/ut/testcase
        ${TOP_DIR}/ascir
        ${TOP_DIR}/ascir/generator
        ${TOP_DIR}/gen_model_info
        ${TOP_DIR}/dtree
        ${TOP_DIR}/test/ut/testcase/gen_model_info
        ${TOP_DIR}/base/metadef/inc/external
        ${TOP_DIR}/base/metadef/inc/graph
        ${TOP_DIR}/base/metadef/inc/graph/ascend_ir
        ${TOP_DIR}/base/metadef/inc
        ${TOP_DIR}/base/metadef/inc/graph/utils
        ${TOP_DIR}/base/metadef/graph
        ${TOP_DIR}/base/metadef
        ${ASCEND_INSTALL_PATH}/include
        ${CMAKE_BINARY_DIR}/proto/metadef_protos
        )

target_compile_options(att_ut PRIVATE
        -g --coverage -fprofile-arcs -ftest-coverage
        -fPIC
        -fno-common
        -Wextra
        -Wfloat-equal
        -fpermissive
        )

target_link_options(att_ut PRIVATE
        -rdynamic
        -Wl,-Bsymbolic
        -Wl,--exclude-libs,All
        )

target_link_libraries(att_ut PRIVATE
        GTest::gtest GTest::gmock GTest::gtest_main -lgcov
        att
        aihac_ir
        aihac_symbolizer
        aihac_ir_register
        ascir_ops_headers
        symengine
        Boost::boost
        register
        graph_base graph error_manager
        exe_graph
        lowering
        rt2_registry_static
        c_sec
        json
        ascend_protobuf
        )
