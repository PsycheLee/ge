# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

if (metadef_FOUND)
  message(STATUS "Package metadef has been found.")
  return()
endif()

set(_cmake_targets_defined "")
set(_cmake_targets_not_defined "")
set(_cmake_expected_targets "")
foreach(_cmake_expected_target IN ITEMS error_manager metadef opp_registry rt2_registry_static1 metadef_headers)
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

# Compute the installation prefix relative to this file.
set(metadef_COMPILER_PREFIX ${ASCEND_INSTALL_PATH}/compiler)
set(metadef_RUNTIME_PREFIX ${ASCEND_INSTALL_PATH}/runtime)
set(metadef_PREFIX ${CMAKE_CURRENT_LIST_DIR}/../../base/metadef)

include(CMakePrintHelpers)
cmake_print_variables(metadef_COMPILER_PREFIX)
cmake_print_variables(metadef_RUNTIME_PREFIX)
cmake_print_variables(metadef_PREFIX)

add_library(error_manager SHARED IMPORTED)

set_target_properties(error_manager PROPERTIES
  INTERFACE_LINK_LIBRARIES "metadef_headers"
)

add_library(metadef SHARED IMPORTED)

add_library(opp_registry SHARED IMPORTED)

add_library(rt2_registry_static1 STATIC IMPORTED)

set_target_properties(rt2_registry_static1 PROPERTIES
        INTERFACE_LINK_LIBRARIES "metadef_headers"
        )

add_library(metadef_headers INTERFACE IMPORTED)

target_include_directories(metadef_headers INTERFACE
    ${metadef_PREFIX}
    ${metadef_PREFIX}/inc
    ${metadef_PREFIX}/inc/common
    ${metadef_PREFIX}/inc/exe_graph
    ${metadef_PREFIX}/inc/external
    ${metadef_PREFIX}/inc/graph
    ${metadef_PREFIX}/inc/graph/utils
    ${metadef_PREFIX}/inc/register
    ${metadef_PREFIX}/third_party/transformer
    ${metadef_PREFIX}/third_party/transformer/inc
    ${metadef_PREFIX}/third_party/transformer/src
    ${metadef_PREFIX}/graph
    ${metadef_PREFIX}/register
    ${metadef_PREFIX}/register/op_tiling
)

if(CMAKE_VERSION VERSION_LESS 3.0.0)
  message(FATAL_ERROR "This file relies on consumers using CMake 3.0.0 or greater.")
endif()


set_property(TARGET error_manager APPEND PROPERTY IMPORTED_CONFIGURATIONS DEBUG)
set_target_properties(error_manager PROPERTIES
  IMPORTED_LINK_DEPENDENT_LIBRARIES_DEBUG "c_sec;slog"
  IMPORTED_LOCATION_DEBUG "${metadef_COMPILER_PREFIX}/lib64/liberror_manager.so"
  IMPORTED_SONAME_DEBUG "liberror_manager.so"
)

set_property(TARGET metadef APPEND PROPERTY IMPORTED_CONFIGURATIONS DEBUG)
set_target_properties(metadef PROPERTIES
        IMPORTED_LINK_DEPENDENT_LIBRARIES_DEBUG "error_manager;c_sec;alog;"
        IMPORTED_LOCATION_DEBUG "${metadef_COMPILER_PREFIX}/lib64/libmetadef.so"
        IMPORTED_SONAME_DEBUG "libmetadef.so"
        )

set_property(TARGET opp_registry APPEND PROPERTY IMPORTED_CONFIGURATIONS DEBUG)
set_target_properties(opp_registry PROPERTIES
        IMPORTED_LINK_DEPENDENT_LIBRARIES_DEBUG "metadef;c_sec;alog;platform"
        IMPORTED_LOCATION_DEBUG "${metadef_COMPILER_PREFIX}/lib64/libopp_registry.so"
        IMPORTED_SONAME_DEBUG "libopp_registry.so"
        )

set_property(TARGET rt2_registry_static1 APPEND PROPERTY IMPORTED_CONFIGURATIONS DEBUG)
set_target_properties(rt2_registry_static1 PROPERTIES
        IMPORTED_LINK_INTERFACE_LANGUAGES_DEBUG "CXX"
        IMPORTED_LOCATION_DEBUG "${metadef_RUNTIME_PREFIX}/lib64/librt2_registry.a"
        )
# Cleanup temporary variables.
set(metadef_COMPILER_PREFIX)
