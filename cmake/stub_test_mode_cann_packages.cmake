# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

# todo 整改后，不再因为XX_DT导致重新configure cmake工程，测试工程的打桩策略保持一致
# todo 整改后，gcov模式下不需要打桩的package,挪到`find_common_cann_packages`中
if (GE_DT)
    message(STATUS "GE DT mode")
    include(cmake/create_headers.cmake)
    find_package(cce MODULE REQUIRED)
    find_package(ascend_hal MODULE REQUIRED)

    set(METADEF_DIR ${CMAKE_CURRENT_LIST_DIR}/../base/metadef)
    if (NOT BUILD_METADEF)
        find_package(metadef MODULE REQUIRED)
        set(GE_METADEF_DIR ${CMAKE_CURRENT_LIST_DIR}/../graph_metadef)
        set(GE_METADEF_INC_DIR ${CMAKE_CURRENT_LIST_DIR}/../inc/graph_metadef)
        target_include_directories(metadef_headers INTERFACE
            ${METADEF_DIR}
            ${METADEF_DIR}/pkg_inc
            ${METADEF_DIR}/inc
            ${METADEF_DIR}/inc/external/graph
            ${METADEF_DIR}/inc/common
            ${METADEF_DIR}/inc/exe_graph
            ${METADEF_DIR}/inc/external
            ${METADEF_DIR}/inc/external/exe_graph/runtime
            ${METADEF_DIR}/inc/graph
            ${METADEF_DIR}/inc/graph/utils
            ${METADEF_DIR}/inc/register
            ${GE_METADEF_DIR}/third_party/transformer
            ${GE_METADEF_DIR}/third_party/transformer/inc
            ${GE_METADEF_DIR}/third_party/transformer/src
            ${GE_METADEF_DIR}/exe_graph
            ${GE_METADEF_DIR}/graph
            ${GE_METADEF_DIR}/register
            ${GE_METADEF_DIR}/register/op_tiling
            ${GE_METADEF_INC_DIR}/graph/ascendc_ir
            ${GE_METADEF_INC_DIR}/graph/ascendc_ir/ascendc_ir_core
            ${GE_METADEF_INC_DIR}/external/graph
        )
    endif ()
    set(PARSER_DIR ${CMAKE_CURRENT_LIST_DIR}/parser)
elseif (ENGINE_DT OR GE_C_DT)
    message(STATUS "ENGINE OR GE_C DT mode")
    add_library(slog_headers INTERFACE)
    target_include_directories(slog_headers INTERFACE
        ${ASCEND_INSTALL_PATH}/include/experiment
        ${ASCEND_INSTALL_PATH}/include/experiment/slog
        ${ASCEND_INSTALL_PATH}/include/experiment/slog/toolchain
    )
    add_library(unified_dlog_headers INTERFACE)
    target_include_directories(unified_dlog_headers INTERFACE
        ${ASCEND_INSTALL_PATH}/include
        ${ASCEND_INSTALL_PATH}/include/toolchain
    )
    add_library(licctrl_headers INTERFACE)
    target_include_directories(licctrl_headers INTERFACE
        ${ASCEND_INSTALL_PATH}/include/experiment
        ${ASCEND_INSTALL_PATH}/include/experiment/licctrl
    )

    include(cmake/function.cmake)
    find_package_if_target_not_exists(slog MODULE REQUIRED)
    find_package_if_target_not_exists(atrace MODULE REQUIRED)
    find_package_if_target_not_exists(compress MODULE REQUIRED)
    find_package_if_target_not_exists(platform MODULE REQUIRED)
    find_package_if_target_not_exists(runtime MODULE REQUIRED)
    find_package_if_target_not_exists(datagw MODULE REQUIRED)
    find_package_if_target_not_exists(mmpa MODULE REQUIRED)
    find_package_if_target_not_exists(msprof MODULE REQUIRED)
    find_package_if_target_not_exists(opcompiler MODULE REQUIRED)
    find_package_if_target_not_exists(graph_tuner MODULE REQUIRED)
    find_package_if_target_not_exists(ascend_hal MODULE REQUIRED)
    find_package_if_target_not_exists(adump MODULE REQUIRED)
    find_package_if_target_not_exists(amct MODULE REQUIRED)
    find_package_if_target_not_exists(cce MODULE REQUIRED)
    find_package_if_target_not_exists(hccl MODULE REQUIRED)
    find_package_if_target_not_exists(graph_tuner MODULE REQUIRED)
    find_package_if_target_not_exists(opat MODULE REQUIRED)
    find_package_if_target_not_exists(qos_manager MODULE REQUIRED)
    find_package_if_target_not_exists(runtime_static MODULE REQUIRED)
    find_package_if_target_not_exists(tprt MODULE REQUIRED)
    find_package_if_target_not_exists(aicpu MODULE REQUIRED)
    find_package_if_target_not_exists(ascendcl MODULE REQUIRED)

    if (NOT BUILD_METADEF)
        # 使用medadef发布包编译
        find_package(metadef MODULE REQUIRED)
    endif()

    set(METADEF_DIR ${CMAKE_CURRENT_LIST_DIR}/../base/metadef)
    set(PARSER_DIR ${CMAKE_CURRENT_LIST_DIR}/parser)
else ()
    message(WARNING "GCOV general mode")
endif ()
