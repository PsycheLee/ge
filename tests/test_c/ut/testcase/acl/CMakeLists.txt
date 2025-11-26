/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

project(ascendcl_c_utest)
set(CMAKE_CXX_STANDARD 11)
if (ENABLE_OPEN_SRC)
    find_package(c_base MODULE REQUIRED)
endif()

set(UT_FILES
    "main.cc"
    "acl_unittest.cc"
    "acl_rt_unittest.cc"
    "model_unittest.cc"
    "acl_mdlDesc_test.cc"
    "enum_test.cc"
)

set(UT_STUBS
    "${CMAKE_CURRENT_SOURCE_DIR}/gmock_executor/ge_executor_stub.cc"
    "${CMAKE_CURRENT_SOURCE_DIR}/stub/acl_ge_stub.cc"
    "${CMAKE_CURRENT_SOURCE_DIR}/stub/runtime_stub.cc"
    "${CMAKE_CURRENT_SOURCE_DIR}/stub/mmpa_api_stub.cc"
)

set(SRC_FILES
    "${BASE_DIR}/c/runtime/callback.c"
    "${BASE_DIR}/c/runtime/host_func.c"
    "${BASE_DIR}/c/runtime/context.c"
    "${BASE_DIR}/c/runtime/device.c"
    "${BASE_DIR}/c/runtime/stream.c"
    "${BASE_DIR}/c/common/acl.c"
    "${BASE_DIR}/c/runtime/memory.c"
    "${BASE_DIR}/c/model/model_config.c"
    "${BASE_DIR}/c/model/model_exec_config.c"
    "${BASE_DIR}/c/model/model.c"
    "${BASE_DIR}/c/model/model_desc.c"
    "${BASE_DIR}/c/types/tensor_desc_internal.c"

)

############ ascendcl_c_utest ############
add_executable(ascendcl_c_utest
               ${UT_FILES}
               ${SRC_FILES}
               ${UT_STUBS}
)

#include directories
target_include_directories(ascendcl_c_utest PRIVATE
    if (NOT ENABLE_OPEN_SRC)
        ${TOP_DIR}/inc
        ${TOP_DIR}/inc/external
    else()
        $<$<BOOL:${ENABLE_OPEN_SRC}>:${ASCEND_INSTALL_PATH}/include>
        $<$<BOOL:${ENABLE_OPEN_SRC}>:${ASCEND_INSTALL_PATH}/include/experiment>
        $<$<BOOL:${ENABLE_OPEN_SRC}>:${CANN_GE_DIR}/inc>
        $<$<BOOL:${ENABLE_OPEN_SRC}>:${ASCEND_OPENSDK_DIR}/include/runtime>
        $<$<BOOL:${ENABLE_OPEN_SRC}>:${ASCEND_OPENSDK_DIR}/include/runtime/runtime>
        $<$<BOOL:${ENABLE_OPEN_SRC}>:${ASCEND_INSTALL_PATH}/include/experiment/msprof>
        $<$<BOOL:${ENABLE_OPEN_SRC}>:${ASCEND_INSTALL_PATH}/include/experiment/slog>
    endif()
        ${BASE_DIR}/inc/external
        ${BASE_DIR}/c/
        ${BASE_DIR}/c/common
        ${BASE_DIR}/c/model
        ${BASE_DIR}/tests/ut/acl/testcase_c/
        ${BASE_DIR}/tests/ut/acl/testcase_c/gmock_executor
        ${BASE_DIR}/tests/ut/acl/testcase_c/stub
        ${BASE_DIR}/tests/depends/
        ${BASE_DIR}/inc/external/acl
        ${BASE_DIR}/tests/depends/
        ${BASE_DIR}/tests/ut
)

target_compile_options(ascendcl_c_utest PRIVATE
    -fsanitize=address -fsanitize=leak
    -g --coverage -fprofile-arcs -ftest-coverage
    -Wall -Wextra -Wfloat-equal -Werror
)

target_compile_definitions(ascendcl_c_utest PRIVATE
    google=ascend_private
    ENABLE_DVPP_INTERFACE
    RUN_TEST
    $<$<STREQUAL:${ENABLE_OPEN_SRC},True>:ONLY_COMPILE_OPEN_SRC>
    $<IF:$<STREQUAL:${TARGET_SYSTEM_NAME},LiteOS>,NANO_OS_TYPE=1,NANO_OS_TYPE=0>
)

target_link_libraries(ascendcl_c_utest PRIVATE
    -fsanitize=address -fsanitize=leak
    $<BUILD_INTERFACE:intf_pub>
    c_base_static
    c_base_headers
    c_sec
    GTest::gtest
    GTest::gtest_main
    GTest::gmock
    GTest::gmock_main
    -lrt
    -ldl
    -lpthread
    -lgcov
)
