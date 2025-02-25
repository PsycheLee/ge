cmake_minimum_required(VERSION 3.16.1)
project(autofuse)

enable_testing()

set(CMAKE_BUILD_TYPE Debug)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
add_compile_options(-D_GLIBCXX_USE_CXX11_ABI=0)

if(EXISTS "${CMAKE_SOURCE_DIR}/.dev_env")
    set(ENABLE_OPEN_SRC True)
endif ()
set(ASCEND_ROOT ${ASCEND_INSTALL_PATH}) # e.g. /usr/local/Ascend/ascend-toolkit/latest
set(ASCEND_OPENSDK ${ASCEND_ROOT}/opensdk/opensdk) # e.g. /usr/local/Ascend/latest/opensdk/opensdk
set(CMAKE_FIND_ROOT_PATH
    ${ASCEND_OPENSDK}/cmake
    ${ASCEND_OPENSDK}/gtest
    ${ASCEND_OPENSDK}/json)
set(ASCEND_INSTALL_PATH ${ASCEND_INSTALL_PATH})

set(CODE_ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR})

if (ENABLE_OPEN_SRC)
    set(METADEF_DIR ${CODE_ROOT_DIR}/base/metadef)
    add_subdirectory(${METADEF_DIR})

    if (NOT DEFINED ASCEND_3RD_LIB_PATH)
        set(ASCEND_3RD_LIB_PATH ${CMAKE_CURRENT_SOURCE_DIR}/output/third_party)
    endif ()

    if (NOT EXISTS "${ASCEND_3RD_LIB_PATH}")
        message(FATAL_ERROR "Error: Directory \"${ASCEND_3RD_LIB_PATH}\" does not exist!\n"
                "Please using build_third_party.sh compile first.")
    endif ()
else ()
    set(METADEF_DIR ${TOP_DIR}/metadef)
endif ()

if (NOT DEFINED CMAKE_MODULE_PATH)
    set(CMAKE_MODULE_PATH
        ${ASCEND_3RD_LIB_PATH}/cmake/modules
        ${METADEF_DIR}/cmake/modules
    )
endif()

if (NOT DEFINED CMAKE_PREFIX_PATH)
    set(CMAKE_PREFIX_PATH
        ${ASCEND_3RD_LIB_PATH}/json
        ${ASCEND_3RD_LIB_PATH}/openssl
        ${ASCEND_3RD_LIB_PATH}/protoc
        ${ASCEND_3RD_LIB_PATH}/protoc_grpc
        ${ASCEND_3RD_LIB_PATH}/grpc
        ${ASCEND_3RD_LIB_PATH}/protobuf_static
        ${ASCEND_3RD_LIB_PATH}/ascend_protobuf
        ${ASCEND_3RD_LIB_PATH}/ascend_protobuf_static
        ${ASCEND_3RD_LIB_PATH}/gtest_shared/lib64/cmake/GTest
        ${ASCEND_3RD_LIB_PATH}/benchmark
        ${ASCEND_3RD_LIB_PATH}/pybind11
        ${ASCEND_3RD_LIB_PATH}/symengine/lib/cmake/symengine
        ${ASCEND_3RD_LIB_PATH}/boost/lib/cmake/Boost-1.82.0
    )
endif()


link_directories(${ASCEND_ROOT}/lib64)
#message("INCLUDE_PATH:${ASCEND_INSTALL_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include")
#include_directories(${ASCEND_INSTALL_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include)
include_directories(${METADEF_DIR}/inc/external)
include_directories(${METADEF_DIR}/inc/external/graph)
include_directories(${METADEF_DIR}/inc/graph)
include_directories(${METADEF_DIR}/inc/graph/ascend_ir)
include_directories(${METADEF_DIR}/inc)
include_directories(${METADEF_DIR}/inc/graph/utils)
include_directories(${METADEF_DIR}/graph)
include_directories(${METADEF_DIR})
include_directories(${CODE_ROOT_DIR}/common)
include_directories(${CODE_ROOT_DIR}/ascir/meta)
include_directories(${CODE_ROOT_DIR}/att)
include_directories(${CODE_ROOT_DIR}/inc)
include_directories(${ASCEND_ROOT}/include)

find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
if (ENABLE_OPEN_SRC)
#    find_package(nlohmann_json REQUIRED)
    find_package(json REQUIRED)
    find_package(GTest REQUIRED)

    find_package(slog)
    find_package(mmpa)
    find_package(runtime)
endif ()

include(GoogleTest)
set(CMAKE_GTEST_DISCOVER_TESTS_DISCOVERY_MODE PRE_TEST)

# Common depends
add_library(depends INTERFACE)
target_link_directories(depends INTERFACE
    ${ASCEND_ROOT}/x86_64-linux/devlib
    ${ASCEND_OPENSDK}/lib/stub)

add_subdirectory(test)
add_subdirectory(tests/st/)

if (DEFINED RUN_TEST)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fprofile-arcs -ftest-coverage")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fprofile-arcs -ftest-coverage")
endif ()

add_subdirectory(ascendc)
add_subdirectory(ascir)
add_subdirectory(optimize)
add_subdirectory(codegen)
add_subdirectory(common)
add_subdirectory(python)
add_library(autofuse_backend SHARED autofuse.cpp)
target_include_directories(autofuse_backend PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(autofuse_backend
        ascir
        optimize
        codegen
        ascend_ir
        ascir_register
        ascgen_log
        graph)
