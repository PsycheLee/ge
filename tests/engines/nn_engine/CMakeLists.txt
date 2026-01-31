# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

if (ENABLE_LLT_COV)
    set(COVERAGE_COMPILER_FLAGS "-g --coverage -fprofile-arcs -fPIC -O0 -ftest-coverage")
    set(CMAKE_CXX_FLAGS "${COVERAGE_COMPILER_FLAGS}")
endif()

if (NOT DEFINED ASCEND_INSTALL_PATH)
    message("Find ge_compiler in fix path /usr/local/Ascend/cann/lib64")
    find_module(ge_compiler_pkg libge_compiler.so /usr/local/Ascend/cann/lib64)
else()
    message("Find ge_compiler in ascend install path ${ASCEND_INSTALL_PATH}/lib64")
    find_module(ge_compiler_pkg libge_compiler.so ${ASCEND_INSTALL_PATH}/lib64)
endif()

if (NOT DEFINED ASCEND_INSTALL_PATH)
    message("Find ge_common in fix path /usr/local/Ascend/cann/lib64")
    find_module(ge_common_pkg libge_common.so /usr/local/Ascend/cann/lib64)
else()
    message("Find ge_common in ascend install path ${ASCEND_INSTALL_PATH}/lib64")
    find_module(ge_common_pkg libge_common.so ${ASCEND_INSTALL_PATH}/lib64)
endif()

set(FE_ROOT_PATH ${AIR_CODE_DIR}/compiler/engines/nn_engine)
set(FFTS_ROOT_PATH ${AIR_CODE_DIR}/compiler/engines/ffts_engine)
set(OP_COMPILE_ADAPTER_ROOT_PATH ${AIR_CODE_DIR}/compiler/opcompiler/op_compile_adapter)
set(FE_TEST_ROOT_PATH ${CMAKE_CURRENT_LIST_DIR})

include(ut/testcase/op_compile_adapter/cmake/third_party/boost.cmake)
include(ut/testcase/op_compile_adapter/cmake/third_party/mockcpp.cmake)

add_subdirectory(depends/slog)
add_subdirectory(depends/mmpa)
add_subdirectory(depends/runtime)
add_subdirectory(depends/te_fusion)
add_subdirectory(depends/graph_tuner)
add_subdirectory(depends/cann_kb)
add_subdirectory(depends/op_tiling)
add_subdirectory(depends/trace)

if (ENABLE_FE_BENCHMARK)
    add_subdirectory(benchmark)
else()
    add_subdirectory(framework/fe_running_env)
    add_subdirectory(ut)
    add_subdirectory(st)
    add_subdirectory(st_whole_process)
endif()