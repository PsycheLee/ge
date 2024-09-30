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
message(STATUS "Using environment variable: $ENV{ATT_PROJECT_PATH}")
# TODO 后续不再使用opensdk，这里需要删掉
SET(INSTALL_BASE_DIR $ENV{INSTALL_BASE_DIR})
message(STATUS "Using environment variable INSTALL_BASE_DIR: ${INSTALL_BASE_DIR}")
message(STATUS "Using environment variable SAMPLE_PROJECT_PATH: ${SAMPLE_PROJECT_PATH}")
message(STATUS "Using environment variable ATT_PROJECT_PATH: ${ATT_PROJECT_PATH}")
message(STATUS "Using environment variable LD_LIBRARY_PATH: $ENV{LD_LIBRARY_PATH}")

link_directories(${ATT_PROJECT_PATH})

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
        # link to opensdk lib
        -L ${INSTALL_BASE_DIR}/lib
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
        # copy ascir_ops.h to project include dir
        ${SAMPLE_PROJECT_PATH}/build/ascir_builtin_ops
        # TODO to be deleted, copy gen_tiling_impl.h to project include dir
        ${ATT_PROJECT_PATH}/
        # TODO to be deleted, copy ascendc_api_perf.h to project include dir
        ${ATT_PROJECT_PATH}/base/
        ${ATT_PROJECT_PATH}/base/metadef/inc
        ${ATT_PROJECT_PATH}/base/metadef/inc/graph
        ${ATT_PROJECT_PATH}/gen_model_info/api_perf_register/
        # MOVE FROM ATT_ST
        ${ATT_PROJECT_PATH}/build/ascir_builtin_ops
        # TODO 后续不再使用opensdk，这里需要替换
        ${INSTALL_BASE_DIR}/json/include
        ${INSTALL_BASE_DIR}/c_sec/include
        ${INSTALL_BASE_DIR}/include/slog

        ${ATT_PROJECT_PATH}/base/metadef/
        ${ATT_PROJECT_PATH}/base/metadef/graph/ascend_ir
        ${ATT_PROJECT_PATH}/base/metadef/inc/external
        ${ATT_PROJECT_PATH}/base/metadef/graph/
        ${ATT_PROJECT_PATH}/base/metadef/graph/debug
        ${ATT_PROJECT_PATH}/ascir
        )
target_compile_options(code_gen PRIVATE ${COMMON_COMPILE_OPTIONS})
target_link_options(code_gen PRIVATE ${COMMON_LINK_OPTIONS})
target_link_libraries(code_gen PRIVATE
        ascir_register # TODO need to pkg to compiler pkg, now should copy file to depends
        graph
        graph_base
        ascend_ir
        error_manager
        symengine # TODO need to pkg to compiler pkg, now should cp to opensdk pkg
        att # TODO need to pkg to compiler pkg, now should cp to opensdk pkg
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
        # TODO to be deleted
        ${INSTALL_BASE_DIR}/json/include
        )