# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.14)
project (ThirdPartyPkg[CXX])

set(CMAKE_VERBOSE_MAKEFILE True)
set(CMAKE_MODULE_PATH
    ${CMAKE_CURRENT_LIST_DIR}/build/modules
)

include(CMakePrintHelpers)
include(CMakePackageConfigHelpers)

message(STATUS "[Third part build] Variables for third_party packages:")
cmake_print_variables(CMAKE_THIRD_PARTY_LIB_DIR)
cmake_print_variables(CMAKE_BUILD_COMPONENT)
cmake_print_variables(ENABLE_BUILD_DEVICE)
cmake_print_variables(USE_CXX11_ABI)
cmake_print_variables(CMAKE_TOOLCHAIN_FILE)
cmake_print_variables(LLVM_PATH)
cmake_print_variables(CMAKE_MODULE_PATH)
cmake_print_variables(FORCE_REBUILD)

# 处理 FORCE_REBUILD 参数
if(FORCE_REBUILD)
    set(FORCE_REBUILD_CANN_3RD true)
    message(STATUS "[Third part build] Force rebuild all modules enabled")
endif()

if(ENABLE_BUILD_DEVICE)
    # 非MDC编译流程
    set(USE_CXX11_ABI 0)
else()
    string(FIND "${CMAKE_TOOLCHAIN_FILE}" "ubuntu18.04-x86_64-llvm-toolchain.cmake" SUBSTRING_FOUND)
    if(SUBSTRING_FOUND GREATER_EQUAL 0)
        set(CMAKE_SKIP_INSTALL_ALL_DEPENDENCY false)
        # MDC编译运行态
        message("[MDC compile] Thirdparty build, MDC compile runtime state.")
        add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=${USE_CXX11_ABI})
    else()
        # MDC编译开发态
        message("[MDC compile] Thirdparty build, MDC compile develop state.")
        set(USE_CXX11_ABI 0)
    endif()
endif()

set(INSTALL_BASE_DIR "")
set(INSTALL_LIBRARY_DIR lib)
set(INSTALL_RUNTIME_DIR bin)
set(INSTALL_INCLUDE_DIR include)
set(INSTALL_CONFIG_DIR cmake)
set(CMAKE_INSTALL_LIBDIR lib)
set(FORCE_REBUILD_CANN_3RD false)
# 标识哪个模块是被明确指定要重新编译的（仅用于单模块编译）
set(TARGET_REBUILD_MODULE "")

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set(CMAKE_C_COMPILER_LAUNCHER ${CCACHE_PROGRAM})
    set(CMAKE_CXX_COMPILER_LAUNCHER ${CCACHE_PROGRAM})
endif(CCACHE_PROGRAM)

if (NOT DEFINED CMAKE_PREFIX_PATH)
    set(CMAKE_PREFIX_PATH
        ${CMAKE_THIRD_PARTY_LIB_DIR}/json
        ${CMAKE_THIRD_PARTY_LIB_DIR}/openssl
        ${CMAKE_THIRD_PARTY_LIB_DIR}/protoc
        ${CMAKE_THIRD_PARTY_LIB_DIR}/protoc_grpc
        ${CMAKE_THIRD_PARTY_LIB_DIR}/grpc
        ${CMAKE_THIRD_PARTY_LIB_DIR}/protobuf_static
        ${CMAKE_THIRD_PARTY_LIB_DIR}/ascend_protobuf
        ${CMAKE_THIRD_PARTY_LIB_DIR}/ascend_protobuf_static
        ${CMAKE_THIRD_PARTY_LIB_DIR}/symengine/lib/cmake/symengine
        ${CMAKE_THIRD_PARTY_LIB_DIR}/boost/lib/cmake/Boost-1.87.0
        ${CMAKE_THIRD_PARTY_LIB_DIR}/zlib
    )
endif()

if (NOT DEFINED CMAKE_MODULE_PATH)
    set(CMAKE_MODULE_PATH
        ${CMAKE_CURRENT_LIST_DIR}/cmake/third_party/scripts/modules
    )
endif()

message(STATUS "[${CMAKE_BUILD_COMPONENT}] third-party process")

# 定义所有可用的模块
set(ALL_AVAILABLE_MODULES zlib ascend_protobuf ascend_protobuf_static grpc json openssl protobuf_static protoc protoc_grpc zlib_bin boost symengine benchmark gtest)

# 处理不同的模块组合
if(CMAKE_BUILD_COMPONENT STREQUAL "all" OR CMAKE_BUILD_COMPONENT STREQUAL "llt")
    # 编译所有三方库
    message(STATUS "[Third part build] Building all modules")
    set(selected_targets
        ascend_protobuf_build
        ascend_protobuf_static_build
        grpc_build
        json_build
        openssl_build
        protobuf_static_build
        protoc_build
        protoc_grpc_build
        zlib_bin_build
        boost_build
        symengine_build
        benchmark_build
        gtest_shared_build
    )
    # 查找所有必需的包
    find_package(json MODULE REQUIRED)
    find_package(openssl MODULE REQUIRED)
    find_package(abseil-cpp MODULE REQUIRED)
    find_package(protoc MODULE REQUIRED)
    find_package(ascend_protobuf_shared MODULE REQUIRED)
    find_package(ascend_protobuf_static MODULE REQUIRED)
    find_package(boost MODULE REQUIRED)
    find_package(symengine MODULE REQUIRED)
    find_package(zlib_bin MODULE REQUIRED)
    find_package(grpc MODULE REQUIRED)
    find_package(protoc_grpc MODULE REQUIRED)
    find_package(protobuf_static MODULE REQUIRED)
    find_package(cares MODULE REQUIRED)
    find_package(re2 MODULE REQUIRED)
    find_package(gbenchmark MODULE REQUIRED)
    find_package(gtest_shared MODULE REQUIRED)
elseif(CMAKE_BUILD_COMPONENT STREQUAL "ge_compiler" OR CMAKE_BUILD_COMPONENT STREQUAL "ge-compiler")
    # ge-compiler: ascend_protobuf, json, openssl, protoc, boost, symengine, zlib_bin
    message(STATUS "[Third part build] Building ge-compiler modules")
    find_package(json MODULE REQUIRED)
    find_package(openssl MODULE REQUIRED)
    find_package(abseil-cpp MODULE REQUIRED)
    find_package(protoc MODULE REQUIRED)
    find_package(ascend_protobuf_shared MODULE REQUIRED)
    find_package(boost MODULE REQUIRED)
    find_package(symengine MODULE REQUIRED)
    find_package(zlib_bin MODULE REQUIRED)
    set(selected_targets
        ascend_protobuf_build
        json_build
        openssl_build
        protoc_build
        boost_build
        symengine_build
        zlib_bin_build
    )
elseif(CMAKE_BUILD_COMPONENT STREQUAL "ge_executor" OR CMAKE_BUILD_COMPONENT STREQUAL "ge-executor")
    # ge-executor: ascend_protobuf, ascend_protobuf_static, grpc, json, protobuf_static, protoc, protoc_grpc, boost, symengine, zlib_bin
    message(STATUS "[Third part build] Building ge-executor modules")
    find_package(grpc MODULE REQUIRED)
    find_package(protoc_grpc MODULE REQUIRED)
    find_package(abseil-cpp MODULE REQUIRED)
    find_package(protobuf_static MODULE REQUIRED)
    find_package(cares MODULE REQUIRED)
    find_package(re2 MODULE REQUIRED)
    find_package(zlib_bin MODULE REQUIRED)
    find_package(openssl MODULE REQUIRED)
    find_package(ascend_protobuf_shared MODULE REQUIRED)
    find_package(ascend_protobuf_static MODULE REQUIRED)
    find_package(json MODULE REQUIRED)
    find_package(protoc MODULE REQUIRED)
    find_package(boost MODULE REQUIRED)
    find_package(symengine MODULE REQUIRED)
    set(selected_targets
        ascend_protobuf_build
        ascend_protobuf_static_build
        grpc_build
        json_build
        protobuf_static_build
        protoc_build
        protoc_grpc_build
        zlib_bin_build
        boost_build
        symengine_build
    )
elseif(CMAKE_BUILD_COMPONENT STREQUAL "dflow")
    # dflow: 除了benchmark和gtest以外的所有三方库
    message(STATUS "[Third part build] Building dflow modules")
    find_package(json MODULE REQUIRED)
    find_package(openssl MODULE REQUIRED)
    find_package(abseil-cpp MODULE REQUIRED)
    find_package(protoc MODULE REQUIRED)
    find_package(ascend_protobuf_shared MODULE REQUIRED)
    find_package(ascend_protobuf_static MODULE REQUIRED)
    find_package(boost MODULE REQUIRED)
    find_package(symengine MODULE REQUIRED)
    find_package(zlib_bin MODULE REQUIRED)
    find_package(grpc MODULE REQUIRED)
    find_package(protoc_grpc MODULE REQUIRED)
    find_package(protobuf_static MODULE REQUIRED)
    find_package(cares MODULE REQUIRED)
    find_package(re2 MODULE REQUIRED)
    set(selected_targets
        ascend_protobuf_build
        ascend_protobuf_static_build
        grpc_build
        json_build
        openssl_build
        protobuf_static_build
        protoc_build
        protoc_grpc_build
        zlib_bin_build
        boost_build
        symengine_build
    )
elseif(CMAKE_BUILD_COMPONENT IN_LIST ALL_AVAILABLE_MODULES)
    # 单个模块编译 - 强制重新编译指定的模块，依赖模块正常处理
    message(STATUS "[Third part build] Building single module: ${CMAKE_BUILD_COMPONENT}")
    message(STATUS "[Third part build] Force rebuild enabled for target module only")
    set(TARGET_REBUILD_MODULE "${CMAKE_BUILD_COMPONENT}")

    if(CMAKE_BUILD_COMPONENT STREQUAL "zlib")
        find_package(zlib MODULE REQUIRED)
        set(selected_targets zlib_build)
    elseif(CMAKE_BUILD_COMPONENT STREQUAL "ascend_protobuf")
        find_package(abseil-cpp MODULE REQUIRED)
        find_package(ascend_protobuf_shared MODULE REQUIRED)
        set(selected_targets ascend_protobuf_build)
    elseif(CMAKE_BUILD_COMPONENT STREQUAL "ascend_protobuf_static")
        find_package(abseil-cpp MODULE REQUIRED)
        find_package(ascend_protobuf_static MODULE REQUIRED)
        set(selected_targets ascend_protobuf_static_build)
    elseif(CMAKE_BUILD_COMPONENT STREQUAL "grpc")
        find_package(abseil-cpp MODULE REQUIRED)
        find_package(protobuf_static MODULE REQUIRED)
        find_package(cares MODULE REQUIRED)
        find_package(re2 MODULE REQUIRED)
        find_package(zlib_bin MODULE REQUIRED)
        find_package(openssl MODULE REQUIRED)
        find_package(grpc MODULE REQUIRED)
        set(selected_targets grpc_build)
    elseif(CMAKE_BUILD_COMPONENT STREQUAL "json")
        find_package(json MODULE REQUIRED)
        set(selected_targets json_build)
    elseif(CMAKE_BUILD_COMPONENT STREQUAL "openssl")
        find_package(openssl MODULE REQUIRED)
        set(selected_targets openssl_build)
    elseif(CMAKE_BUILD_COMPONENT STREQUAL "protobuf_static")
        find_package(abseil-cpp MODULE REQUIRED)
        find_package(protobuf_static MODULE REQUIRED)
        set(selected_targets protobuf_static_build)
    elseif(CMAKE_BUILD_COMPONENT STREQUAL "protoc")
        find_package(abseil-cpp MODULE REQUIRED)
        find_package(protoc MODULE REQUIRED)
        set(selected_targets protoc_build)
    elseif(CMAKE_BUILD_COMPONENT STREQUAL "protoc_grpc")
        find_package(abseil-cpp MODULE REQUIRED)
        find_package(protobuf_static MODULE REQUIRED)
        find_package(cares MODULE REQUIRED)
        find_package(re2 MODULE REQUIRED)
        find_package(protoc_grpc MODULE REQUIRED)
        set(selected_targets protoc_grpc_build)
    elseif(CMAKE_BUILD_COMPONENT STREQUAL "zlib_bin")
        find_package(zlib_bin MODULE REQUIRED)
        set(selected_targets zlib_bin_build)
    elseif(CMAKE_BUILD_COMPONENT STREQUAL "boost")
        find_package(boost MODULE REQUIRED)
        set(selected_targets boost_build)
    elseif(CMAKE_BUILD_COMPONENT STREQUAL "symengine")
        find_package(boost MODULE REQUIRED)
        find_package(symengine MODULE REQUIRED)
        set(selected_targets symengine_build)
    elseif(CMAKE_BUILD_COMPONENT STREQUAL "benchmark")
        find_package(gbenchmark MODULE REQUIRED)
        set(selected_targets benchmark_build)
    elseif(CMAKE_BUILD_COMPONENT STREQUAL "gtest")
        find_package(gtest_shared MODULE REQUIRED)
        set(selected_targets gtest_shared_build)
    else()
        message(FATAL_ERROR "[Third part build] Unknown module: ${CMAKE_BUILD_COMPONENT}")
        message(STATUS "Available modules: all, llt, ge_compiler, ge_executor, dflow,")
        message(STATUS "                    zlib, ascend_protobuf, ascend_protobuf_static, grpc, json,")
        message(STATUS "                    openssl, protobuf_static, protoc, protoc_grpc, zlib_bin,")
        message(STATUS "                    boost, symengine, benchmark, gtest")
    endif()
endif()

message(STATUS "[Third part build] Building default targets")
add_custom_target(select_targets)
foreach(dep ${selected_targets})
    if(TARGET ${dep})
        add_dependencies(select_targets ${dep})
        message(STATUS "[Third part build] add dependence:${dep} success.")
    else()
        message(STATUS "[Third part build] add dependence:${dep} ignored.")
    endif()
endforeach()

install(DIRECTORY ${CMAKE_CURRENT_LIST_DIR}/scripts/modules
        DESTINATION ${CMAKE_THIRD_PARTY_LIB_DIR}/cmake
)