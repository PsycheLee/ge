# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

add_library(profiler_stub SHARED src/profiler_stub.cc src/dump_stub.cc)
target_link_libraries(profiler_stub
    PRIVATE
        intf_pub
        runtime_headers
        c_sec
    PUBLIC
        msprof_headers
        adump_headers
)
target_include_directories(profiler_stub SYSTEM PRIVATE
        ${AIR_CODE_DIR}/inc/framework
        ${METADEF_DIR}/inc/external
        ${METADEF_DIR}/inc
        ${ASCEND_INSTALL_PATH}/pkg_inc/adump
        ${ASCEND_INSTALL_PATH}/include/experiment/adump/external
        ${ASCEND_3RD_LIB_PATH}/json/include
        )
set_target_properties(profiler_stub PROPERTIES LIBRARY_OUTPUT_NAME profapi)

stub_module(profapi_share profiler_stub)
stub_module(msprofiler_fwk_share profiler_stub)
stub_module(ascend_dump profiler_stub)
stub_module(adump_server profiler_stub)
stub_module(adcore profiler_stub)
