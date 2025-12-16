# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================
set(TRACE_SRC_CPP
        atrace_api_stub.cc)

add_library(atrace_stub SHARED
        ${TRACE_SRC_CPP})

target_compile_options(atrace_stub PRIVATE
        -Dgoogle=ascend_private)

target_link_libraries(atrace_stub
    PRIVATE
        intf_pub
        c_sec
    PUBLIC
        atrace_headers
)

stub_module(atrace_share atrace_stub)
stub_module(atrace atrace_stub)
