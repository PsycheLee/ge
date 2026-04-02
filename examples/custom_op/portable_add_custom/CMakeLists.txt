cmake_minimum_required(VERSION 3.14)
project(portable_add_custom LANGUAGES CXX)

option(PORTABLE_ADD_BUILD_CUSTOM_OP "Build placeholder custom op shared library" ON)
option(PORTABLE_ADD_BUILD_IR_DEMO "Build IR demo executable" ON)
option(PORTABLE_ADD_BUILD_OM_DEMO "Build OM runtime demo executable" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(COMMON_COMPILE_OPTIONS
    -Wall
    -Wextra
    -Wno-unused-parameter
)

set(PROJECT_OUTPUT_DIR "${CMAKE_SOURCE_DIR}/output")
file(MAKE_DIRECTORY "${PROJECT_OUTPUT_DIR}")
set(GE_ROOT_DIR "${CMAKE_SOURCE_DIR}/../../..")

set(ASCEND_HOME_PATH_OVERRIDE "" CACHE PATH "Optional ASCEND_HOME_PATH override")
if(ASCEND_HOME_PATH_OVERRIDE)
  set(ASCEND_HOME_PATH "${ASCEND_HOME_PATH_OVERRIDE}")
else()
  set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
endif()

if(ASCEND_HOME_PATH)
  message(STATUS "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}")
else()
  message(WARNING "ASCEND_HOME_PATH is empty. Placeholder build still proceeds.")
endif()

if(PORTABLE_ADD_BUILD_CUSTOM_OP)
  add_library(cust_opapi SHARED
    src/custom_op.cpp
  )
  target_compile_options(cust_opapi PRIVATE ${COMMON_COMPILE_OPTIONS})
  target_compile_definitions(cust_opapi PRIVATE _GLIBCXX_USE_CXX11_ABI=0)

  if(ASCEND_HOME_PATH)
    target_include_directories(cust_opapi PRIVATE
      "${GE_ROOT_DIR}/inc/graph_metadef/external"
      "${ASCEND_HOME_PATH}/include"
      "${ASCEND_HOME_PATH}/include/graph"
      "${ASCEND_HOME_PATH}/include/register"
      "${ASCEND_HOME_PATH}/include/external"
    )
    target_link_directories(cust_opapi PRIVATE "${ASCEND_HOME_PATH}/lib64")
    target_link_libraries(cust_opapi PRIVATE
      -Wl,--no-as-needed
      ascendcl
      graph
      lowering
      -Wl,--as-needed
    )
  endif()

  set_target_properties(cust_opapi PROPERTIES
    OUTPUT_NAME "cust_opapi"
    LIBRARY_OUTPUT_DIRECTORY "${PROJECT_OUTPUT_DIR}"
  )
endif()

if(PORTABLE_ADD_BUILD_IR_DEMO)
  add_executable(portable_add_demo_ir
    ir/demo.cc
  )
  target_compile_options(portable_add_demo_ir PRIVATE ${COMMON_COMPILE_OPTIONS})
  target_compile_definitions(portable_add_demo_ir PRIVATE _GLIBCXX_USE_CXX11_ABI=0)

  if(ASCEND_HOME_PATH)
    target_include_directories(portable_add_demo_ir PRIVATE
      "${ASCEND_HOME_PATH}/include"
      "${ASCEND_HOME_PATH}/include/graph"
      "${ASCEND_HOME_PATH}/include/external"
      "${ASCEND_HOME_PATH}/include/ge"
      "${ASCEND_HOME_PATH}/include/parser"
      "${ASCEND_HOME_PATH}/include/graph"
      "${ASCEND_HOME_PATH}/include/graph/op"
      "${ASCEND_HOME_PATH}/opp/built-in/op_proto/inc"
      "${CMAKE_SOURCE_DIR}/../../../tests/autofuse/framework/eager_style_graph_builder"
    )
    target_link_directories(portable_add_demo_ir PRIVATE "${ASCEND_HOME_PATH}/lib64")
    target_link_libraries(portable_add_demo_ir PRIVATE
      graph
      ge_compiler
      ascendcl
      graph_base
    )
  endif()

  set_target_properties(portable_add_demo_ir PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()

if(PORTABLE_ADD_BUILD_OM_DEMO)
  add_executable(portable_add_demo_om
    src/sample_portable_add_custom_om.cpp
  )
  target_compile_options(portable_add_demo_om PRIVATE ${COMMON_COMPILE_OPTIONS})
  target_compile_definitions(portable_add_demo_om PRIVATE _GLIBCXX_USE_CXX11_ABI=0)

  if(ASCEND_HOME_PATH)
    target_include_directories(portable_add_demo_om PRIVATE
      "${ASCEND_HOME_PATH}/include"
    )
    target_link_directories(portable_add_demo_om PRIVATE "${ASCEND_HOME_PATH}/lib64")
    target_link_libraries(portable_add_demo_om PRIVATE
      ascendcl
    )
  endif()

  set_target_properties(portable_add_demo_om PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()
