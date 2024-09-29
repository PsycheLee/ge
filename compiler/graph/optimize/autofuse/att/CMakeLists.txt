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
project (Att[CXX])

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

SET(TOP_DIR ${CMAKE_CURRENT_SOURCE_DIR})
if (DEFINED DEFINE_ASCIR OR DEFINED RUN_TEST)
    add_subdirectory(${TOP_DIR}/base/metadef)
endif ()

if (NOT DEFINED INSTALL_BASE_DIR)
    SET(INSTALL_BASE_DIR "/home/jenkins/Ascend/ascend-toolkit/latest/opensdk/opensdk")
endif()
if (NOT DEFINED CMAKE_MODULE_PATH)
    set(CMAKE_MODULE_PATH
        ${ASCEND_3RD_LIB_PATH}/cmake/modules
        ${CMAKE_CURRENT_LIST_DIR}/cmake/modules
    )
endif()

if (NOT DEFINED CMAKE_PREFIX_PATH)
    set(CMAKE_PREFIX_PATH
        ${ASCEND_3RD_LIB_PATH}/symengine/lib/cmake/symengine
        ${ASCEND_3RD_LIB_PATH}/boost/lib/cmake/Boost-1.82.0
        ${ASCEND_3RD_LIB_PATH}/json
    )
endif()

include(CMakePrintHelpers)
message(STATUS "Variables in Att project:")
cmake_print_variables(CMAKE_PREFIX_PATH)
cmake_print_variables(INSTALL_BASE_DIR)
cmake_print_variables(ENABLE_OPEN_SRC)

find_package(SymEngine CONFIG REQUIRED)
find_package(Boost CONFIG REQUIRED)
find_package(json MODULE REQUIRED)

if(DEFINED RUN_TEST)
    add_definitions(-DRUN_TEST)
endif()

if(DEFINED DEFINE_ASCIR)
message(STATUS "DEFINE_ASCIR is defined")
file(GLOB SOURCES
    ${TOP_DIR}/base/*.cpp
    ${TOP_DIR}/generator/preprocess/*.cpp
    ${TOP_DIR}/generator/solver_pass/*.cpp
    ${TOP_DIR}/generator/solver_pass_gen/*.cpp
    ${TOP_DIR}/generator/solver_pass_gen/general_solver/*.cpp
    ${TOP_DIR}/generator/solver_pass_gen/l0_solver/*.cpp
    ${TOP_DIR}/generator/solver_pass_gen/l2_solver/*.cpp
    ${TOP_DIR}/generator/extra_info_gen/*.cpp
    ${TOP_DIR}/generator/generator_utils/*.cpp
    ${TOP_DIR}/generator/tiling_data_gen/*.cpp
    ${TOP_DIR}/util/*.cpp
    ${TOP_DIR}/gen_model_info/api_perf_register/*.cpp
    ${TOP_DIR}/gen_model_info/expr_gen/*.cpp
    ${TOP_DIR}/gen_model_info/parser/*.cpp
    ${TOP_DIR}/gen_model_info/pass/*.cpp
    ${TOP_DIR}/gen_model_info/*.cpp
    ${TOP_DIR}/gen_model_info/api_tiling_gen/*.cpp
    ${TOP_DIR}/gen_model_info/sketch_gen/*.cpp
    ${TOP_DIR}/gen_tiling_impl.cpp
    )
else()
message(STATUS "DEFINE_ASCIR is not defined")
file(GLOB SOURCES
    ${TOP_DIR}/base/*.cpp
    ${TOP_DIR}/generator/preprocess/*.cpp
    ${TOP_DIR}/generator/solver_pass/*.cpp
    ${TOP_DIR}/generaotr/extra_info_gen/*.cpp
    ${TOP_DIR}/generator/solver_pass_gen/*.cpp
    ${TOP_DIR}/generator/solver_pass_gen/general_solver/*.cpp
    ${TOP_DIR}/generator/solver_pass_gen/l0_solver/*.cpp
    ${TOP_DIR}/generator/solver_pass_gen/l2_solver/*.cpp
    ${TOP_DIR}/generator/extra_info_gen/*.cpp
    ${TOP_DIR}/generator/generator_utils/*.cpp
    ${TOP_DIR}/generator/tiling_data_gen/*.cpp
    ${TOP_DIR}/util/*.cpp
    )
endif()


if(DEFINED RUN_TEST)
  add_library(att SHARED
      ${TOP_DIR}/generator/high_perf_tiling_code_gen_impl.cpp
      ${TOP_DIR}/generator/tiling_code_gen_impl.cpp
      ${TOP_DIR}/generator/tiling_code_generator.cpp
      ${SOURCES}
      )
else()
  add_executable(att
      ${TOP_DIR}/generator/high_perf_tiling_code_gen_impl.cpp
      ${TOP_DIR}/generator/tiling_code_gen_impl.cpp
      ${TOP_DIR}/generator/tiling_code_generator.cpp
      ${SOURCES}
      )
endif() 
target_include_directories(att PRIVATE
        ${TOP_DIR}
        ${TOP_DIR}/base
        ${TOP_DIR}/util
        ${TOP_DIR}/common_utils
        ${TOP_DIR}/generator
        ${TOP_DIR}/generator/preprocess
        ${TOP_DIR}/generator/solver_pass_gen
        ${TOP_DIR}/ascir
        ${TOP_DIR}/ascir/generator
        ${TOP_DIR}/gen_model_info
        ${TOP_DIR}/base/metadef/inc/external
        ${TOP_DIR}/base/metadef/inc/graph
        ${TOP_DIR}/base/metadef/inc
        ${TOP_DIR}/base/metadef/inc/graph/utils
        ${TOP_DIR}/base/metadef/graph
        ${TOP_DIR}/base/metadef
        ${INSTALL_BASE_DIR}/../../x86_64-linux/include
        )

add_definitions(-DFORMULAS_PERF)

if(DEFINED RUN_TEST)
target_compile_options(att PRIVATE
        -g --coverage -fprofile-arcs -ftest-coverage
        -fPIC
        -fno-common
        -Wextra
        -Wfloat-equal
        -fpermissive
        )
else()
target_compile_options(att PRIVATE
        -fPIC
        -fno-common
        -Wextra
        -Wfloat-equal
        -Werror
        )
endif()

target_link_options(att PRIVATE
        -rdynamic
        -Wl,-Bsymbolic
        -Wl,--exclude-libs,All
        -L ${INSTALL_BASE_DIR}/lib
        )

if(DEFINED RUN_TEST)
    target_link_libraries(att PRIVATE
        -lgcov
        symengine
        Boost::boost
        json
        )
    add_subdirectory(test)
else()
    target_link_libraries(att PRIVATE
        symengine
        Boost::boost
        json
    )
endif()
if (DEFINED DEFINE_ASCIR OR DEFINED RUN_TEST)
    add_subdirectory(ascir)
endif ()