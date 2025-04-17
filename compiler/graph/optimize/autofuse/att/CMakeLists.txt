# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

# include ge_log
set(ge_log_utils_src
${CODE_ROOT_DIR}/att/util/log/ge_log.h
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

file(GLOB_RECURSE ATT_SRCS CONFIGURE_DEPENDS
        "${CODE_ROOT_DIR}/att/generator/*.cpp"
        "${CODE_ROOT_DIR}/att/dtree/*.cpp"
        "${CODE_ROOT_DIR}/att/util/*.cpp"
        "${CODE_ROOT_DIR}/att/gen_model_info/*.cpp")

target_sources(aihac_codegen PRIVATE
    ${CODE_ROOT_DIR}/att/gen_tiling_impl.cpp
    ${ATT_SRCS}
)

target_include_directories(aihac_codegen PRIVATE
    ${CODE_ROOT_DIR}/att
    ${CODE_ROOT_DIR}/att/../common
    ${CODE_ROOT_DIR}/att/../inc/
    ${CODE_ROOT_DIR}/att/base
    ${CODE_ROOT_DIR}/att/util
    ${CODE_ROOT_DIR}/att/common_utils
    ${CODE_ROOT_DIR}/att/generator
    ${CODE_ROOT_DIR}/att/generator/preprocess
    ${CODE_ROOT_DIR}/att/generator/solver_pass_gen
    ${CODE_ROOT_DIR}/att/ascir
    ${CODE_ROOT_DIR}/att/dtree
    ${CODE_ROOT_DIR}/att/ascir/generator
    ${CODE_ROOT_DIR}/att/gen_model_info
    ${CODE_ROOT_DIR}/att/dtree
    ${ASCEND_INSTALL_PATH}/include
    ${CMAKE_BINARY_DIR}/proto/metadef_protos
)
