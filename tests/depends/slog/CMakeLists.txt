# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================
set(CMAKE_CXX_STANDARD 17)
file(GLOB_RECURSE SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "src/*.cc")

add_library(ascendalog SHARED ${SRC_FILES})
target_compile_options(ascendalog PRIVATE -g -O0)
target_link_libraries(ascendalog PRIVATE intf_pub
        PUBLIC slog_headers
        )
stub_module(unified_dlog ascendalog)
stub_module(slog ascendalog)
stub_module(slog_stub ascendalog)
stub_module(parser_slog_stub ascendalog)
