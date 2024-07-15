# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

if (tprt_FOUND)
    message(STATUS "Package tprt has been found.")
    return()
endif()

set(_cmake_targets_defined "")
set(_cmake_targets_not_defined "")
set(_cmake_expected_targets "")
foreach(_cmake_expected_target IN ITEMS tprt tprt_headers)
    list(APPEND _cmake_expected_targets "${_cmake_expected_target}")
    if(TARGET "${_cmake_expected_target}")
        list(APPEND _cmake_targets_defined "${_cmake_expected_target}")
    else()
        list(APPEND _cmake_targets_not_defined "${_cmake_expected_target}")
    endif()
endforeach()
unset(_cmake_expected_target)

if(_cmake_targets_defined STREQUAL _cmake_expected_targets)
    unset(_cmake_targets_defined)
    unset(_cmake_targets_not_defined)
    unset(_cmake_expected_targets)
    unset(CMAKE_IMPORT_FILE_VERSION)
    cmake_policy(POP)
    return()
endif()

if(NOT _cmake_targets_defined STREQUAL "")
    string(REPLACE ";" ", " _cmake_targets_defined_text "${_cmake_targets_defined}")
    string(REPLACE ";" ", " _cmake_targets_not_defined_text "${_cmake_targets_not_defined}")
    message(FATAL_ERROR "Some (but not all) targets in this export set were already defined.\nTargets Defined: ${_cmake_targets_defined_text}\nTargets not yet defined: ${_cmake_targets_not_defined_text}\n")
endif()
unset(_cmake_targets_defined)
unset(_cmake_targets_not_defined)
unset(_cmake_expected_targets)

find_path(_INCLUDE_DIR
    NAMES experiment/tprt/src/api/cpp/graph.hpp
    NO_CMAKE_SYSTEM_PATH
    NO_CMAKE_FIND_ROOT_PATH)

find_library(tprt_SHARED_LIBRARY
    NAMES libtprt.so
    PATH_SUFFIXES lib64
    NO_CMAKE_SYSTEM_PATH
    NO_CMAKE_FIND_ROOT_PATH)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(tprt
    FOUND_VAR
        tprt_FOUND
    REQUIRED_VARS
        _INCLUDE_DIR
        tprt_SHARED_LIBRARY
)

if(tprt_FOUND)
    set(tprt_INCLUDE_DIR "${_INCLUDE_DIR}/experiment")
    include(CMakePrintHelpers)
    message(STATUS "Variables in tprt module:")
    cmake_print_variables(tprt_INCLUDE_DIR)
    cmake_print_variables(tprt_SHARED_LIBRARY)

    add_library(tprt SHARED IMPORTED)
    set_target_properties(tprt PROPERTIES
        INTERFACE_LINK_LIBRARIES "tprt_headers"
        IMPORTED_LINK_DEPENDENT_LIBRARIES "mmpa;c_sec;alog"
        IMPORTED_LOCATION "${tprt_SHARED_LIBRARY}"
    )

    add_library(tprt_headers INTERFACE IMPORTED)
    set_target_properties(tprt_headers PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${tprt_INCLUDE_DIR};${tprt_INCLUDE_DIR}/tprt;${tprt_INCLUDE_DIR}/tprt/src;${tprt_INCLUDE_DIR}/tprt/src/api;${tprt_INCLUDE_DIR}/tprt/src/api/c;${tprt_INCLUDE_DIR}/tprt/src/api/cpp"
    )

    include(CMakePrintHelpers)
    cmake_print_properties(TARGETS tprt
        PROPERTIES INTERFACE_LINK_LIBRARIES IMPORTED_LINK_DEPENDENT_LIBRARIES IMPORTED_LOCATION
    )
    cmake_print_properties(TARGETS tprt_headers
        PROPERTIES INTERFACE_INCLUDE_DIRECTORIES
    )
endif()

# Cleanup temporary variables.
set(_INCLUDE_DIR)
