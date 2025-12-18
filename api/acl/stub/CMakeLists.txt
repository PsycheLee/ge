# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

##################################################################################################################
add_custom_target(
    stub_src ALL
    DEPENDS  ${CMAKE_CURRENT_BINARY_DIR}/cblas_stub.cpp
             ${CMAKE_CURRENT_BINARY_DIR}/op_compiler_stub.cpp
             ${CMAKE_CURRENT_BINARY_DIR}/op_executor_stub.cpp
             ${CMAKE_CURRENT_BINARY_DIR}/mdl_stub.cpp
)
if(NOT BUILD_PKG_COMPONENT)
    # TODO:待整包下线后删除
    add_custom_command(
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/cblas_stub.cpp
            ${CMAKE_CURRENT_BINARY_DIR}/op_compiler_stub.cpp
            ${CMAKE_CURRENT_BINARY_DIR}/op_executor_stub.cpp
            ${CMAKE_CURRENT_BINARY_DIR}/mdl_stub.cpp
        COMMAND echo "Generating stub files:cblas_stub.cpp, op_compiler_stub.cpp, op_executor_stub.cpp, mdl_stub.cpp."
                && ${HI_PYTHON} ${CMAKE_CURRENT_LIST_DIR}/gen_stubapi.py
                ${CMAKE_CURRENT_LIST_DIR}/../include/external/acl/ops
                ${CMAKE_CURRENT_LIST_DIR}/../include/external/acl
                ${CMAKE_CURRENT_LIST_DIR}/../include/external/acl
                ${CMAKE_CURRENT_LIST_DIR}/../include/external/acl
                ${CMAKE_CURRENT_BINARY_DIR}/cblas_stub.cpp
                ${CMAKE_CURRENT_BINARY_DIR}/op_compiler_stub.cpp
                ${CMAKE_CURRENT_BINARY_DIR}/op_executor_stub.cpp
                ${CMAKE_CURRENT_BINARY_DIR}/mdl_stub.cpp
                && echo "Generating stub files end."
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS gen_stubapi.py
        ${CMAKE_CURRENT_LIST_DIR}/../include/external/acl/ops
        ${CMAKE_CURRENT_LIST_DIR}/../include/external/acl
        ${CMAKE_CURRENT_LIST_DIR}/../include/external/acl
        ${CMAKE_CURRENT_LIST_DIR}/../include/external/acl
    )
else()
    add_custom_command(
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/cblas_stub.cpp
            ${CMAKE_CURRENT_BINARY_DIR}/op_compiler_stub.cpp
            ${CMAKE_CURRENT_BINARY_DIR}/op_executor_stub.cpp
            ${CMAKE_CURRENT_BINARY_DIR}/mdl_stub.cpp
        COMMAND echo "Generating stub files:cblas_stub.cpp, op_compiler_stub.cpp, op_executor_stub.cpp, mdl_stub.cpp."
                && ${HI_PYTHON} ${CMAKE_CURRENT_LIST_DIR}/gen_stubapi.py
                ${CMAKE_CURRENT_LIST_DIR}/../../../inc/external/acl/ops
                ${CMAKE_CURRENT_LIST_DIR}/../../../inc/external/acl
                ${CMAKE_CURRENT_LIST_DIR}/../../../inc/external/acl
                ${CMAKE_CURRENT_LIST_DIR}/../../../inc/external/acl
                ${CMAKE_CURRENT_BINARY_DIR}/cblas_stub.cpp
                ${CMAKE_CURRENT_BINARY_DIR}/op_compiler_stub.cpp
                ${CMAKE_CURRENT_BINARY_DIR}/op_executor_stub.cpp
                ${CMAKE_CURRENT_BINARY_DIR}/mdl_stub.cpp
                && echo "Generating stub files end."
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS gen_stubapi.py
        ${CMAKE_CURRENT_LIST_DIR}/../../../inc/external/acl/ops
        ${CMAKE_CURRENT_LIST_DIR}/../../../inc/external/acl
        ${CMAKE_CURRENT_LIST_DIR}/../../../inc/external/acl
        ${CMAKE_CURRENT_LIST_DIR}/../../../inc/external/acl
    )
endif()
#----------------------------------------------------------------------------------------------------------------#
############ stub/libacl_cblas.so ############
add_library(stub_acl_cblas SHARED
    ${CMAKE_CURRENT_BINARY_DIR}/cblas_stub.cpp
)

if(NOT BUILD_PKG_COMPONENT)
    # TODO:待整包下线后删除
    target_include_directories(stub_acl_cblas PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/../include/external/acl/ops
        ${ASCEND_OPENSDK_DIR}/include/ascendcl/external
    )
else()
    target_include_directories(stub_acl_cblas PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/../../../inc/external
        ${CMAKE_CURRENT_LIST_DIR}/../../../inc/external/acl
        ${CMAKE_CURRENT_LIST_DIR}/../../../inc/external/acl/ops
        ${ASCEND_INSTALL_PATH}/include
        ${ASCEND_INSTALL_PATH}/include/acl
    )
endif()

target_compile_definitions(stub_acl_cblas PRIVATE
    _FORTIFY_SOURCE=2
)

set_target_properties(stub_acl_cblas
    PROPERTIES
    OUTPUT_NAME acl_cblas
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/stub
)

target_link_libraries(stub_acl_cblas PRIVATE
    $<BUILD_INTERFACE:intf_pub>
    $<$<NOT:$<STREQUAL:${TARGET_SYSTEM_NAME},Android>>:-lrt>
    -ldl
)
#----------------------------------------------------------------------------------------------------------------#
############ stub/libacl_op_compiler.so ############
add_library(stub_acl_op_compiler SHARED
    ${CMAKE_CURRENT_BINARY_DIR}/op_compiler_stub.cpp
)

if(NOT BUILD_PKG_COMPONENT)
    # TODO:待整包下线后删除
    target_include_directories(stub_acl_op_compiler PRIVATE
        ${ASCEND_OPENSDK_DIR}/include/ascendcl/external/acl
    )
else()
    target_include_directories(stub_acl_op_compiler PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/../../../inc/external
        ${CMAKE_CURRENT_LIST_DIR}/../../../inc/external/acl
        ${ASCEND_INSTALL_PATH}/include
        ${ASCEND_INSTALL_PATH}/include/acl
    )
endif()

target_compile_definitions(stub_acl_op_compiler PRIVATE
    _FORTIFY_SOURCE=2
)
set_target_properties(stub_acl_op_compiler
    PROPERTIES
    OUTPUT_NAME acl_op_compiler
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/stub
)

target_link_libraries(stub_acl_op_compiler PRIVATE
    $<BUILD_INTERFACE:intf_pub>
    $<$<NOT:$<STREQUAL:${TARGET_SYSTEM_NAME},Android>>:-lrt>
    -ldl
)
##################################################################################################################

#----------------------------------------------------------------------------------------------------------------#
############ stub/libacl_op_executor.so ############
add_library(stub_acl_op_executor SHARED
    ${CMAKE_CURRENT_BINARY_DIR}/op_executor_stub.cpp
)

if(NOT BUILD_PKG_COMPONENT)
    # TODO:待整包下线后删除
    target_include_directories(stub_acl_op_executor PRIVATE
        ${ASCEND_OPENSDK_DIR}/include/ascendcl/external/acl
    )
else()
    target_include_directories(stub_acl_op_executor PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/../../../inc/external
        ${CMAKE_CURRENT_LIST_DIR}/../../../inc/external/acl
        ${ASCEND_INSTALL_PATH}/include
        ${ASCEND_INSTALL_PATH}/include/acl
    )
endif()

target_compile_definitions(stub_acl_op_executor PRIVATE
    _FORTIFY_SOURCE=2
)
set_target_properties(stub_acl_op_executor
    PROPERTIES
    OUTPUT_NAME acl_op_executor
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/stub
)

target_link_libraries(stub_acl_op_executor PRIVATE
    $<BUILD_INTERFACE:intf_pub>
    $<$<NOT:$<STREQUAL:${TARGET_SYSTEM_NAME},Android>>:-lrt>
    -ldl
)
##################################################################################################################

#----------------------------------------------------------------------------------------------------------------#
############ stub/libacl_mdl.so ############
add_library(stub_acl_mdl SHARED
    ${CMAKE_CURRENT_BINARY_DIR}/mdl_stub.cpp
)

if(NOT BUILD_PKG_COMPONENT)
    # TODO:待整包下线后删除
    target_include_directories(stub_acl_mdl PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/../include/external
        ${CMAKE_CURRENT_LIST_DIR}/../include/external/acl
    )
else()
    target_include_directories(stub_acl_mdl PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/../../../inc/external
        ${CMAKE_CURRENT_LIST_DIR}/../../../inc/external/acl
        ${ASCEND_INSTALL_PATH}/include
        ${ASCEND_INSTALL_PATH}/include/acl
    )
endif()

target_include_directories(stub_acl_mdl PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../include/external
    ${CMAKE_CURRENT_LIST_DIR}/../include/external/acl
)
target_compile_definitions(stub_acl_mdl PRIVATE
    _FORTIFY_SOURCE=2
)
set_target_properties(stub_acl_mdl
    PROPERTIES
    OUTPUT_NAME acl_mdl
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/stub
)

target_link_libraries(stub_acl_mdl PRIVATE
    acl_rt
    $<BUILD_INTERFACE:intf_pub>
    $<$<NOT:$<STREQUAL:${TARGET_SYSTEM_NAME},Android>>:-lrt>
    -ldl
)
##################################################################################################################
