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
project (SampleProject)

# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================
add_compile_options(-std=c++17)
add_definitions(-D_GLIBCXX_USE_CXX11_ABI=0)
include(CMakePrintHelpers)
SET(SAMPLE_PROJECT_PATH ${CMAKE_CURRENT_SOURCE_DIR})
SET(ATT_PROJECT_PATH $ENV{ATT_PROJECT_PATH})
message(STATUS "Using environment variable ATT_PROJECT_PATH: $ENV{ATT_PROJECT_PATH}")
message(STATUS "Using environment variable SAMPLE_PROJECT_PATH: ${SAMPLE_PROJECT_PATH}")
message(STATUS "Using environment variable ATT_PROJECT_PATH: ${ATT_PROJECT_PATH}")
message(STATUS "Using environment variable LD_LIBRARY_PATH: $ENV{LD_LIBRARY_PATH}")
message(STATUS "Using environment variable ASCEND_INSTALL_PATH: ${ASCEND_INSTALL_PATH}")

foreach(dir $ENV{LD_LIBRARY_PATH})
    file(TO_CMAKE_PATH "${dir}" dir)
    message(STATUS "Using environment variable enum: ${dir}")
    link_directories(${dir})
endforeach()

set(CMAKE_VERBOSE_MAKEFILE ON)

file(GLOB USER_SOURCES
        ${SAMPLE_PROJECT_PATH}/user_src/*.cpp
        )

file(GLOB SAMPLE_PROJECT_COMMON_SOURCE
        ${SAMPLE_PROJECT_PATH}/depends/common/*.cpp
        )

file(GLOB SAMPLE_PROJECT_CODE_GEN_SOURCES
        ${SAMPLE_PROJECT_PATH}/gen_code_st/*.cpp
        ${SAMPLE_PROJECT_PATH}/gen_code_st/utils/*.cpp
        ${SAMPLE_PROJECT_COMMON_SOURCE}
        )

set(COMMON_COMPILE_OPTIONS
        -fPIC
        -fno-common
        -Wextra
        -Wfloat-equal
        -g -O0
        )
set(COMMON_LINK_OPTIONS
        -rdynamic
        -Wl,-Bsymbolic
        -Wl,--exclude-libs,-rpath
        -L ${ASCEND_3RD_LIB_PATH}/symengine/lib
        )

add_executable(code_gen
        ${USER_SOURCES}
        ${SAMPLE_PROJECT_CODE_GEN_SOURCES}
        )

target_include_directories(code_gen PRIVATE
        ${SAMPLE_PROJECT_PATH}
        ${SAMPLE_PROJECT_PATH}/user_inc
        ${SAMPLE_PROJECT_PATH}/depends/ascir
        ${SAMPLE_PROJECT_PATH}/depends/common
        ${SAMPLE_PROJECT_PATH}/build/ascir_builtin_ops
        ${ATT_PROJECT_PATH}/
        ${ATT_PROJECT_PATH}/base/
        ${ATT_PROJECT_PATH}/base/metadef/inc
        ${ATT_PROJECT_PATH}/base/metadef/inc/graph
        ${ATT_PROJECT_PATH}/gen_model_info/api_perf_register/
        ${ATT_PROJECT_PATH}/build/ascir_builtin_ops
        ${ATT_PROJECT_PATH}/base/metadef/
        ${ATT_PROJECT_PATH}/base/metadef/graph/ascend_ir
        ${ATT_PROJECT_PATH}/base/metadef/inc/external
        ${ATT_PROJECT_PATH}/base/metadef/graph/
        ${ATT_PROJECT_PATH}/base/metadef/graph/debug
        ${ATT_PROJECT_PATH}/ascir
        ${ASCEND_INSTALL_PATH}/include
        ${ASCEND_3RD_LIB_PATH}/json/include
        )
target_compile_options(code_gen PRIVATE ${COMMON_COMPILE_OPTIONS})
target_link_options(code_gen PRIVATE ${COMMON_LINK_OPTIONS})
target_link_libraries(code_gen PRIVATE
        ascir_register # depend on metadef
        graph
        graph_base
        ascend_ir
        error_manager
        symengine # depend on metadef
        att # depend on att source
        )

file(GLOB SAMPLE_PROJECT_DATA_GEN_SOURCE
        ${SAMPLE_PROJECT_PATH}/gen_data_st/*.cpp
        )

# all st file copy to st_project dir
# file tiling_func_st.cpp
# file tiling_data.h(in st_project)
# file tiling_func.cpp
# file input_shapes.json
add_executable(data_gen
        ${SAMPLE_PROJECT_DATA_GEN_SOURCE}
        ${SAMPLE_PROJECT_COMMON_SOURCE}
        )
target_compile_options(data_gen PRIVATE ${COMMON_COMPILE_OPTIONS})
target_link_options(data_gen PRIVATE ${COMMON_LINK_OPTIONS})
target_include_directories(data_gen PRIVATE
        ${SAMPLE_PROJECT_PATH}
        ${SAMPLE_PROJECT_PATH}/user_inc
        ${SAMPLE_PROJECT_PATH}/gen_data_st/stub
        ${SAMPLE_PROJECT_PATH}/depends/common
        ${ASCEND_3RD_LIB_PATH}/json/include
        )