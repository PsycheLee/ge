# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================
# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

cmake_minimum_required(VERSION 3.14)
project (TestProject)
add_compile_options(-std=c++17)
add_definitions(-D_GLIBCXX_USE_CXX11_ABI=0)
include(CMakePrintHelpers)

SET(METADEF_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../base/metadef)
SET(ATT_PROJECT_PATH ${CMAKE_CURRENT_SOURCE_DIR}/../../)
SET(BUILT_METADEF_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../base/metadef)
message(STATUS "Using environment variable ASCEND_INSTALL_PATH: ${ASCEND_INSTALL_PATH}")
message(STATUS "Using environment variable METADEF_DIR: ${METADEF_DIR}")
message(STATUS "Using environment variable BUILT_METADEF_DIR: ${BUILT_METADEF_DIR}")
message(STATUS "Using environment variable ASCEND_3RD_LIB_PATH: ${ASCEND_3RD_LIB_PATH}")
message(STATUS "Using environment variable LD_LIBRARY_PATH: $ENV{LD_LIBRARY_PATH}")

set(CMAKE_VERBOSE_MAKEFILE ON)

set(COMMON_COMPILE_OPTIONS
        -fPIC
        -lc
        -fno-common
        -Wextra
        -Wfloat-equal
        -g -O0
        )
set(COMMON_LINK_OPTIONS
        -rdynamic
        -Wl,-Bsymbolic
        -Wl,--exclude-libs,-rpath
        )

file(GLOB TILING_CODES
    ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp
    ${ATT_PROJECT_PATH}/sample/depends/fake/*.cpp
    )

link_directories(${BUILT_METADEF_DIR}/exe_graph
    ${BUILT_METADEF_DIR}/graph
    ${BUILT_METADEF_DIR}/register
    ${ASCEND_3RD_LIB_PATH}
    )
add_executable(tiling_func
        ${TILING_CODES}
        )

target_compile_options(tiling_func PRIVATE ${COMMON_COMPILE_OPTIONS})
target_link_options(tiling_func PRIVATE ${COMMON_LINK_OPTIONS})
target_include_directories(tiling_func PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${ATT_PROJECT_PATH}/sample/depends/fake
        ${METADEF_DIR}
        ${METADEF_DIR}/inc
        ${METADEF_DIR}/inc/external
        ${METADEF_DIR}/inc/graph
        ${METADEF_DIR}/inc/graph/ascend_ir
        ${METADEF_DIR}/inc/graph/utils
        ${METADEF_DIR}/graph
        ${ASCEND_INSTALL_PATH}/include
        )

target_link_libraries(tiling_func PRIVATE
        graph_base
        graph
        exe_graph
        register
        c_sec
        )
