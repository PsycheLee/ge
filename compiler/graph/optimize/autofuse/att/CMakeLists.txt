# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

if(DEFINED RUN_TEST_ATT)
    cmake_minimum_required(VERSION 3.14)
    project (Att[CXX])
endif()
add_compile_options(-std=c++17)
add_definitions(-D_GLIBCXX_USE_CXX11_ABI=0)

SET(TOP_DIR ${CMAKE_CURRENT_SOURCE_DIR})
SET(ENABLE_SYMENGINE "on")
if (DEFINED RUN_TEST_ATT)
    # 显式指定二进制目录
    set(METADEF_BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/../../base/metadef)
    message("Source directory: ${TOP_DIR}/../base/metadef")
    message("Binary directory: ${METADEF_BINARY_DIR}")
    add_subdirectory(${TOP_DIR}/../base/metadef ${METADEF_BINARY_DIR})
endif ()
if (DEFINED RUN_TEST_ATT)
    if (NOT DEFINED CMAKE_MODULE_PATH)
        set(CMAKE_MODULE_PATH
                ${ASCEND_3RD_LIB_PATH}/cmake/modules
                ${CMAKE_CURRENT_LIST_DIR}/../cmake/modules
                ${TOP_DIR}/../base/metadef/cmake/modules
        )
    endif ()
endif ()

if (DEFINED RUN_TEST_ATT)
    if (NOT DEFINED CMAKE_PREFIX_PATH)
        set(CMAKE_PREFIX_PATH
                ${ASCEND_3RD_LIB_PATH}/symengine/lib/cmake/symengine
                ${ASCEND_3RD_LIB_PATH}/boost/lib/cmake/Boost-1.82.0
                ${ASCEND_3RD_LIB_PATH}/protoc
                ${ASCEND_3RD_LIB_PATH}/protobuf_static
                ${ASCEND_3RD_LIB_PATH}/ascend_protobuf
                ${ASCEND_3RD_LIB_PATH}/ascend_protobuf_static
                ${ASCEND_3RD_LIB_PATH}/json
        )
    endif ()
endif ()

include(CMakePrintHelpers)
message(STATUS "Variables in Att project:")
cmake_print_variables(CMAKE_PREFIX_PATH)
cmake_print_variables(INSTALL_BASE_DIR)
cmake_print_variables(ENABLE_OPEN_SRC)

if (ENABLE_OPEN_SRC)
    find_package(SymEngine CONFIG REQUIRED)
    find_package(Boost CONFIG REQUIRED)
    find_package(json MODULE REQUIRED)
    find_package(protoc MODULE REQUIRED)
    find_package(slog MODULE REQUIRED)
    find_package(mmpa MODULE REQUIRED)
    find_package(ascend_protobuf_shared MODULE REQUIRED)
    find_package(ascend_protobuf_static MODULE REQUIRED)
endif ()

if(DEFINED RUN_TEST_ATT OR DEFINED RUN_TEST)
    add_definitions(-DRUN_TEST)
endif()

file(GLOB SOURCES
    ${TOP_DIR}/generator/preprocess/*.cpp
    ${TOP_DIR}/generator/solver_pass/*.cpp
    ${TOP_DIR}/generator/solver_pass_gen/*.cpp
    ${TOP_DIR}/generator/solver_pass_gen/axes_reorder_solver/*.cpp
    ${TOP_DIR}/generator/solver_pass_gen/general_solver/*.cpp
    ${TOP_DIR}/generator/solver_pass_gen/golden_solver/*.cpp
    ${TOP_DIR}/generator/solver_pass_gen/l0_solver/*.cpp
    ${TOP_DIR}/generator/solver_pass_gen/l2_solver/*.cpp
    ${TOP_DIR}/generator/extra_info_gen/*.cpp
    ${TOP_DIR}/generator/decision_tree/cache_gen/*.cpp
    ${TOP_DIR}/generator/generator_utils/*.cpp
    ${TOP_DIR}/generator/tiling_data_gen/*.cpp
    ${TOP_DIR}/generator/decision_tree/*.cpp
    ${TOP_DIR}/../common/*.cpp
    ${TOP_DIR}/../common/autofuse_config/*.cc
    ${TOP_DIR}/util/*.cpp
    ${TOP_DIR}/gen_model_info/axes_priority_reg/*.cpp
    ${TOP_DIR}/gen_model_info/api_perf_register/*.cpp
    ${TOP_DIR}/gen_model_info/expr_gen/*.cpp
    ${TOP_DIR}/gen_model_info/parser/*.cpp
    ${TOP_DIR}/gen_model_info/pass/*.cpp
    ${TOP_DIR}/gen_model_info/*.cpp
    ${TOP_DIR}/gen_model_info/axes_priority_reg/*.cpp
    ${TOP_DIR}/gen_model_info/api_tiling_gen/*.cpp
    ${TOP_DIR}/gen_model_info/sketch_gen/*.cpp
    ${TOP_DIR}/gen_tiling_impl.cpp
    ${TOP_DIR}/dtree/*.cpp
    )

add_library(att SHARED
        ${TOP_DIR}/generator/axes_reorder_tiling_code_gen_impl.cpp
        ${TOP_DIR}/generator/high_perf_tiling_code_gen_impl.cpp
        ${TOP_DIR}/generator/golden_tiling_code_gen_impl.cpp
        ${TOP_DIR}/generator/tiling_code_gen_impl.cpp
        ${TOP_DIR}/generator/tiling_code_generator.cpp
        ${SOURCES}
)
target_include_directories(att PRIVATE
        ${TOP_DIR}
        ${TOP_DIR}/../common
        ${TOP_DIR}/../inc/
        ${TOP_DIR}/base
        ${TOP_DIR}/util
        ${TOP_DIR}/common_utils
        ${TOP_DIR}/generator
        ${TOP_DIR}/generator/preprocess
        ${TOP_DIR}/generator/solver_pass_gen
        ${TOP_DIR}/ascir
        ${TOP_DIR}/dtree
        ${TOP_DIR}/ascir/generator
        ${TOP_DIR}/gen_model_info
        ${TOP_DIR}/dtree
        # ${TOP_DIR}/base/metadef/inc/external
        # ${TOP_DIR}/base/metadef/inc/graph
        # ${TOP_DIR}/base/metadef/inc/graph/ascend_ir
        # ${TOP_DIR}/base/metadef/inc
        # ${TOP_DIR}/base/metadef/inc/graph/utils
        # ${TOP_DIR}/base/metadef/graph
        # ${TOP_DIR}/base/metadef
        ${ASCEND_INSTALL_PATH}/include
        ${CMAKE_BINARY_DIR}/proto/metadef_protos
        )

add_definitions(-DFORMULAS_PERF)

# include ge_log
set(ge_log_utils_src
        ${TOP_DIR}/util/log/ge_log.h
)
add_custom_command(OUTPUT ge_log_utils_src.h
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMAND cat ${ge_log_utils_src}
        | sed "'1i\\R\"===('" | sed "'$$a\\)===\"'"
        > ${CMAKE_CURRENT_BINARY_DIR}/ge_log_utils_src.h
        DEPENDS ${ge_log_utils_src}
)

add_custom_target(ge_log_utils_text ALL DEPENDS ge_log_utils_src.h)
add_library(ge_log_utils INTERFACE)
target_include_directories(ge_log_utils INTERFACE
        ${CMAKE_CURRENT_BINARY_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR})
add_dependencies(ge_log_utils ge_log_utils_text)

target_compile_options(att PRIVATE
        -fPIC
        -fno-common
        -Wextra
        -Wfloat-equal
        -Werror
)

target_link_options(att PRIVATE
        -rdynamic
        -Wl,-Bsymbolic
        -Wl,--exclude-libs,All
        )

target_link_libraries(att PRIVATE
        -lgcov
        symengine
        Boost::boost
        json
        aihac_ir
        aihac_symbolizer
        graph_base
        graph
        error_manager
        ascend_protobuf
        ge_log_utils
)

if (DEFINED RUN_TEST_ATT)
    target_compile_options(att PRIVATE
            -g --coverage -fprofile-arcs -ftest-coverage
    )
    target_link_libraries(att PRIVATE
            -lgcov
    )
    add_subdirectory(test)
    add_subdirectory(ascir)
    set(SLOG_DIR ${TOP_DIR}/../tests/depends/slog)
    add_subdirectory(${TOP_DIR}/../tests/depends/slog ${SLOG_DIR})
endif ()

if (DEFINED ENABLE_OPEN_SRC)
    target_link_libraries(att PUBLIC
            $<BUILD_INTERFACE:mmpa_headers>
            $<BUILD_INTERFACE:slog_headers>
            mmpa
            slog
    )
endif ()
