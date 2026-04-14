cmake_minimum_required(VERSION 3.16)
project(minidag CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(MINIDAG_ENABLE_TESTS "Enable minidag tests" OFF)

set(MINIDAG_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include)

set(MINIDAG_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/src/node.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/edge.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/graph.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/stream_allocator.cpp
)

add_library(minidag_core STATIC ${MINIDAG_SOURCES})
target_include_directories(minidag_core PUBLIC
    $<BUILD_INTERFACE:${MINIDAG_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:include>
)

if (MINIDAG_ENABLE_TESTS)
    enable_testing()
    find_package(GTest REQUIRED)

    add_executable(minidag_graph_test tests/graph_test.cpp)
    target_link_libraries(minidag_graph_test minidag_core GTest::gtest_main)
    add_test(NAME minidag_graph_test COMMAND minidag_graph_test)
endif()

if (DEFINED GE_INCLUDE_DIR AND DEFINED GE_LIB_DIR)
    message(STATUS "Building minidag_adapter with GE support")

    set(MINIDAG_ADAPTER_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/src/dag_adapter.cpp
    )

    add_library(minidag_adapter STATIC ${MINIDAG_ADAPTER_SOURCES})
    target_include_directories(minidag_adapter PUBLIC
        $<BUILD_INTERFACE:${MINIDAG_INCLUDE_DIR}>
        $<BUILD_INTERFACE:${GE_INCLUDE_DIR}>
    )
    target_link_libraries(minidag_adapter PUBLIC minidag_core)
endif()

install(TARGETS minidag_core
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
    INCLUDES DESTINATION include
)

install(DIRECTORY ${MINIDAG_INCLUDE_DIR}/minidag
    DESTINATION include
    FILES_MATCHING PATTERN "*.h"
)
