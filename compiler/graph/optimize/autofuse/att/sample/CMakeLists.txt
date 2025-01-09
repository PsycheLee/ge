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
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O0 -g -fsanitize=address -fsanitize=leak -fsanitize-recover=address")
set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -fsanitize=address -fsanitize=leak -fsanitize-recover=address")
include(CMakePrintHelpers)
string(TOLOWER ${CMAKE_SYSTEM_NAME} system_name_lower)
if (NOT DEFINED CMAKE_INCLUDE_PATH)
    set(CMAKE_INCLUDE_PATH
            ${ASCEND_INSTALL_PATH}/${CMAKE_SYSTEM_PROCESSOR}-${system_name_lower}/include
            )
endif()
if (NOT DEFINED CMAKE_LIBRARY_PATH)
    set(CMAKE_LIBRARY_PATH
            ${ASCEND_INSTALL_PATH}/${CMAKE_SYSTEM_PROCESSOR}-${system_name_lower}/
            )
endif()
if (NOT DEFINED CMAKE_MODULE_PATH)
    set(CMAKE_MODULE_PATH
            ${ASCEND_3RD_LIB_PATH}/cmake/modules
            ${CMAKE_CURRENT_LIST_DIR}/depends/cmake/modules
            )
endif()
if (NOT DEFINED CMAKE_PREFIX_PATH)
    set(CMAKE_PREFIX_PATH
            ${ASCEND_3RD_LIB_PATH}/symengine/lib/cmake/symengine
            )
endif()
set(SAMPLE_PROJECT_PATH ${CMAKE_CURRENT_SOURCE_DIR})
set(METADEF_DIR ${ATT_PROJECT_PATH}/base/metadef)
message(STATUS "Using environment variable ATT_PROJECT_PATH: ${ATT_PROJECT_PATH}")
message(STATUS "Using environment variable SAMPLE_PROJECT_PATH: ${SAMPLE_PROJECT_PATH}")
message(STATUS "Using environment variable LD_LIBRARY_PATH: $ENV{LD_LIBRARY_PATH}")
message(STATUS "Using environment variable ASCEND_INSTALL_PATH: ${ASCEND_INSTALL_PATH}")
message(STATUS "Using environment variable GEN_TARGET: ${GEN_TARGET}")
message(STATUS "Using environment variable ASCEND_3RD_LIB_PATH: ${ASCEND_3RD_LIB_PATH}")
message(STATUS "Using environment variable METADEF_DIR: ${METADEF_DIR}")
message(STATUS "Using environment variable:")
cmake_print_variables(CMAKE_MODULE_PATH)
cmake_print_variables(CMAKE_PREFIX_PATH)
cmake_print_variables(CMAKE_INCLUDE_PATH)
cmake_print_variables(CMAKE_LIBRARY_PATH)
find_package(SymEngine CONFIG REQUIRED)
find_package(securec MODULE REQUIRED)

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

add_library(ascir_custom_ops SHARED ${SAMPLE_PROJECT_PATH}/user_src/custom_ascir.cpp)
target_link_options(ascir_custom_ops PRIVATE
        -rdynamic
        -Wl,-Bsymbolic
        -Wl,--exclude-libs,All
        )
target_link_libraries(ascir_custom_ops PRIVATE ascir_register)
target_include_directories(ascir_custom_ops PRIVATE
        ${METADEF_DIR}
        ${METADEF_DIR}/inc
        ${METADEF_DIR}/inc/graph
        ${METADEF_DIR}/inc/graph/ascend_ir
        ${METADEF_DIR}/inc/external
        ${METADEF_DIR}/graph/ascend_ir
        ${METADEF_DIR}/graph/ascend_ir/generator
        ${ASCEND_INSTALL_PATH}/include
        )

set(custom_ops_header_dir ${CMAKE_BINARY_DIR})
set(ops_header_dir ${ATT_PROJECT_PATH}/build/ascir_builtin_ops)
include(${METADEF_DIR}/graph/ascend_ir/generator/external_generator.cmake)
ascir_generate(ascir_custom_ops ${ops_header_dir} ${CMAKE_BINARY_DIR}/libascir_custom_ops.so ${custom_ops_header_dir}/ascir_custom_ops.h)

add_custom_target(ascir_custom_ops_header ALL DEPENDS ${custom_ops_header_dir}/ascir_custom_ops.h)
add_library(ascir_custom_ops_headers INTERFACE)
target_include_directories(ascir_custom_ops_headers INTERFACE ${custom_ops_header_dir})
add_dependencies(ascir_custom_ops_headers ascir_custom_ops_header)

add_executable(code_gen
        ${USER_SOURCES}
        ${SAMPLE_PROJECT_CODE_GEN_SOURCES}
        )

target_include_directories(code_gen PRIVATE
        ${SAMPLE_PROJECT_PATH}
        ${SAMPLE_PROJECT_PATH}/user_inc
        ${SAMPLE_PROJECT_PATH}/depends/fake
        ${SAMPLE_PROJECT_PATH}/depends/common
        ${SAMPLE_PROJECT_PATH}/build/ascir_builtin_ops
        ${ATT_PROJECT_PATH}/
        ${ATT_PROJECT_PATH}/base/
        ${METADEF_DIR}
        ${METADEF_DIR}/inc
        ${METADEF_DIR}/inc/graph
        ${METADEF_DIR}/inc/graph/ascend_ir
        ${METADEF_DIR}/inc/external
        ${METADEF_DIR}/graph/
        ${METADEF_DIR}/graph/debug
        ${METADEF_DIR}/graph/ascend_ir
        ${ATT_PROJECT_PATH}/gen_model_info/api_perf_register/
        ${ATT_PROJECT_PATH}/build/ascir_builtin_ops
        ${ATT_PROJECT_PATH}/ascir
        ${ASCEND_INSTALL_PATH}/include
        ${ASCEND_3RD_LIB_PATH}/json/include
        )
target_compile_options(code_gen PRIVATE ${COMMON_COMPILE_OPTIONS})
target_link_options(code_gen PRIVATE ${COMMON_LINK_OPTIONS})
target_link_libraries(code_gen PRIVATE
        ascir_register # depend on metadef
        graph_base
        graph
        expression
        ascend_ir
        error_manager
        ascir_custom_ops_headers
        symengine # depend on metadef
        att # depend on att source
        c_sec
        )

if(GEN_TARGET STREQUAL "code_with_ctx")
    file(GLOB SAMPLE_PROJECT_DATA_GEN_SOURCE
            ${SAMPLE_PROJECT_PATH}/gen_data_st/*.cpp
            ${SAMPLE_PROJECT_PATH}/depends/fake/*.cpp
            ${ATT_PROJECT_PATH}/test/st/testcase/check_input/stub_node.cpp
            )
else()
    file(GLOB SAMPLE_PROJECT_DATA_GEN_SOURCE
            ${SAMPLE_PROJECT_PATH}/gen_data_st/*.cpp
            )
endif()

add_executable(gen_struct
        ${SAMPLE_PROJECT_PATH}/depends/binary/create_struct.cpp
        )
target_compile_options(gen_struct PRIVATE ${COMMON_COMPILE_OPTIONS})

# all st file copy to st_project dir
# file tiling_func_st.cpp
# file tiling_data.h(in st_project)
# file tiling_func.cpp
# file input_shapes.json
add_executable(data_gen
        ${SAMPLE_PROJECT_DATA_GEN_SOURCE}
        ${SAMPLE_PROJECT_COMMON_SOURCE}
        )
target_compile_options(data_gen PRIVATE -DDEBUG ${COMMON_COMPILE_OPTIONS})
target_link_options(data_gen PRIVATE ${COMMON_LINK_OPTIONS})
target_include_directories(data_gen PRIVATE
        ${SAMPLE_PROJECT_PATH}
        ${SAMPLE_PROJECT_PATH}/user_inc
        ${SAMPLE_PROJECT_PATH}/gen_data_st/stub
        ${SAMPLE_PROJECT_PATH}/depends/fake
        ${SAMPLE_PROJECT_PATH}/depends/common
        ${ASCEND_3RD_LIB_PATH}/json/include
        ${ASCEND_INSTALL_PATH}/include
        ${METADEF_DIR}
        ${METADEF_DIR}/inc
        ${METADEF_DIR}/inc/external
        ${ATT_PROJECT_PATH}/test/st/testcase
        )
# tiling context depend on platform, need to mock platform and c_sec
if(GEN_TARGET STREQUAL "code_with_ctx")
    target_link_libraries(data_gen PRIVATE
            graph_base
            graph
            error_manager
            exe_graph
            register
            c_sec
            )
else()
    target_link_libraries(data_gen PRIVATE
            register
            )
endif()
