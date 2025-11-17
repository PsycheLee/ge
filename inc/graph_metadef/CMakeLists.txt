# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

if (NOT DEFINED GE_METADEF_INC_DIR)
    # 黄区编译兼容处理
    set(METADEF_DIR ${TOP_DIR}/metadef)
    if(NOT IS_SYMLINK ${METADEF_DIR}/proto)
        return()
        set(GE_METADEF_DIR ${METADEF_DIR})
        set(GE_METADEF_INC_DIR ${METADEF_DIR}/inc)
    else ()
        set(GE_METADEF_DIR ${TOP_DIR}/air/graph_metadef)
        set(GE_METADEF_INC_DIR ${TOP_DIR}/air/inc/graph_metadef)
    endif ()
endif()

target_include_directories(metadef_headers INTERFACE
    $<BUILD_INTERFACE:${METADEF_DIR}/inc/external/base>
    $<BUILD_INTERFACE:${METADEF_DIR}/inc/external/exe_graph>
    $<BUILD_INTERFACE:${AIR_CODE_DIR}/inc>
    $<BUILD_INTERFACE:${GE_METADEF_INC_DIR}>
    $<BUILD_INTERFACE:${GE_METADEF_INC_DIR}/common>
    $<BUILD_INTERFACE:${GE_METADEF_INC_DIR}/exe_graph>
    $<BUILD_INTERFACE:${GE_METADEF_INC_DIR}/external>
    $<BUILD_INTERFACE:${GE_METADEF_INC_DIR}/external/exe_graph>
    $<BUILD_INTERFACE:${GE_METADEF_INC_DIR}/external/op_common>
    $<BUILD_INTERFACE:${GE_METADEF_INC_DIR}/graph>
    $<BUILD_INTERFACE:${GE_METADEF_INC_DIR}/graph/utils>
    $<BUILD_INTERFACE:${GE_METADEF_INC_DIR}/register>
    $<INSTALL_INTERFACE:include/base>
    $<INSTALL_INTERFACE:include/graph>
    $<INSTALL_INTERFACE:include/base/exe_graph>
    $<INSTALL_INTERFACE:pkg_inc>
    $<INSTALL_INTERFACE:pkg_inc/base>

    # --------------------start------------------------
    $<BUILD_INTERFACE:${GE_METADEF_DIR}>
    $<BUILD_INTERFACE:${GE_METADEF_DIR}/third_party/transformer>
    $<BUILD_INTERFACE:${GE_METADEF_DIR}/third_party/transformer/inc>
    $<BUILD_INTERFACE:${GE_METADEF_DIR}/third_party/transformer/src>
    $<BUILD_INTERFACE:${GE_METADEF_DIR}/exe_graph>
    $<BUILD_INTERFACE:${GE_METADEF_DIR}/graph>
    $<BUILD_INTERFACE:${GE_METADEF_DIR}/register>
    $<BUILD_INTERFACE:${GE_METADEF_DIR}/register/op_tiling>
    # ---------------------end-----------------------
)

target_include_directories(metadef_headers BEFORE INTERFACE
    $<INSTALL_INTERFACE:include>
    $<INSTALL_INTERFACE:include/graph>
)

message(STATUS "inc gaph_metadef")
#恢复原有metadef头文件，减少依赖组件的修改

# 此处需要解决源码依赖，当前从run包目录拷贝的是符号链接，无法正确指向头文件
# if (NOT EXISTS "${ASCEND_INSTALL_PATH}/include/graph")
    message(STATUS "copy head files from ${METADEF_DIR}/inc/external/graph to ${GE_METADEF_INC_DIR}/external/graph")
    # 兼容以./方式包含其他头文件，如#include "./operator.h"
    file(GLOB METADEF_HEAD_FILES "${METADEF_DIR}/inc/external/graph/*.h")
    file(COPY ${METADEF_HEAD_FILES} DESTINATION ${GE_METADEF_INC_DIR}/external/graph)
# else ()
#     message(STATUS "copy head files from ${ASCEND_INSTALL_PATH}/include/graph to ${GE_METADEF_INC_DIR}/external/graph")
#     # 兼容以./方式包含其他头文件，如#include "./operator.h"
#     file(GLOB METADEF_HEAD_FILES "${ASCEND_INSTALL_PATH}/include/graph/*.h")
#     file(COPY ${METADEF_HEAD_FILES} DESTINATION ${GE_METADEF_INC_DIR}/external/graph)
# endif ()

get_target_property(INCLUDE_PATHS metadef_headers INTERFACE_INCLUDE_DIRECTORIES)
foreach(line IN LISTS INCLUDE_PATHS)
    message(STATUS "metadef_headers ${line}")
endforeach()
