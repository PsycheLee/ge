cmake_minimum_required(VERSION 3.16)

project(samples)
set(ASCEND_INSTALL_PATH $ENV{ASCEND_HOME_PATH})
set(ASCEND_LIB_DIR ${ASCEND_INSTALL_PATH}/lib64)
set(ASCEND_DEVLIB_DIR ${ASCEND_INSTALL_PATH}/devlib)
message(STATUS "ASCEND_LIB_DIR = ${ASCEND_LIB_DIR}")

set(CMAKE_CXX_STANDARD 17)
add_compile_definitions(
        _GLIBCXX_USE_CXX11_ABI=0
        google=ascend_private
)

include_directories(${ASCEND_INSTALL_PATH})
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

set(CMAKE_PREFIX_PATH ${ASCEND_LIB_DIR} ${CMAKE_PREFIX_PATH})

find_library(GE_COMPILE NAMES ge_compiler REQUIRED HINTS ${ASCEND_LIB_DIR})
find_library(GE_RUNNER NAMES ge_runner REQUIRED HINTS ${ASCEND_LIB_DIR})
find_library(ACL_RT NAMES acl_rt REQUIRED HINTS ${ASCEND_LIB_DIR} ${ASCEND_DEVLIB_DIR})
find_library(ACL_MDL NAMES acl_mdl REQUIRED HINTS ${ASCEND_LIB_DIR} ${ASCEND_DEVLIB_DIR})

add_subdirectory(src)
add_executable(offline_compile_sample main.cpp)
target_link_options(offline_compile_sample PRIVATE -Wl,--no-as-needed)
target_link_libraries(offline_compile_sample PRIVATE offline_graph_showcase ${GE_RUNNER} ${GE_COMPILE}
 ${ACL_RT} ${ACL_MDL})
