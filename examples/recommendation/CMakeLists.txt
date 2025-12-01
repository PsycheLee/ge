cmake_minimum_required(VERSION 3.14)
project(recomand_network_use)

if (DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else ()
    set(ASCEND_PATH /usr/local/Ascend/ascend-toolkit/latest)
endif ()

set(common_compile_options
        -std=c++17
        -Wall
)

message(STATUS "Ascend Toolkit path: ${ASCEND_PATH}")

# 第一个可执行文件
add_executable(recomand_base src/recomand.cpp)

# 第二个可执行文件
add_executable(recomand_with_multi_instance_H2D_AIcoreNum src/recomand_high_perf.cpp)

set(ASCEND_INCLUDE_DIRS
        ${CMAKE_SOURCE_DIR}/src
        ${ASCEND_PATH}/include
        ${ASCEND_PATH}/include/ge
        ${ASCEND_PATH}/include/parser
        ${ASCEND_PATH}/include/acl
)

set(ASCEND_LIB_DIRS
        ${ASCEND_PATH}/lib64
)

set(ASCEND_LIBS
        ge_compiler
        graph
        graph_base
        ge_common
        ge_common_base
        ascendcl
        ge_runner
        fmk_parser
)

# 检查库是否存在
foreach(LIB ${ASCEND_LIBS})
    find_library(${LIB}_PATH ${LIB} PATHS ${ASCEND_LIB_DIRS})
    if(NOT ${LIB}_PATH)
        message(FATAL_ERROR "Required library not found: ${LIB}")
    else()
        message(STATUS "Found library: ${LIB} at ${${LIB}_PATH}")
    endif()
endforeach()

function(setup_target target_name)
    target_include_directories(${target_name} PRIVATE ${ASCEND_INCLUDE_DIRS})
    target_link_directories(${target_name} PRIVATE ${ASCEND_LIB_DIRS})
    target_link_libraries(${target_name} PRIVATE ${ASCEND_LIBS})
    target_compile_options(${target_name} PRIVATE ${common_compile_options})
endfunction()

setup_target(recomand_base)
setup_target(recomand_with_multi_instance_H2D_AIcoreNum)