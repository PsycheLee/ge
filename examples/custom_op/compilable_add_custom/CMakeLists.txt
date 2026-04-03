cmake_minimum_required(VERSION 3.14)
project(compilable_add_custom LANGUAGES CXX)

# 分别控制 GE 交付件、AIR 导出程序、OM 执行程序的构建。
option(COMPILABLE_ADD_BUILD_CUSTOM_OP "Build libcust_opapi.so for GE" ON)
option(COMPILABLE_ADD_BUILD_IR_DEMO "Build AIR graph demo for ATC" ON)
option(COMPILABLE_ADD_BUILD_MODEL_EXEC "Build OM execution demo" ON)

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

# 与 sample 运行时目录对齐：so、air、om 都统一放到 output/ 下。
set(PROJECT_OUTPUT_DIR "${CMAKE_SOURCE_DIR}/output")
file(MAKE_DIRECTORY "${PROJECT_OUTPUT_DIR}")
set(KERNEL_SOURCE_FILE "${CMAKE_SOURCE_DIR}/ge/add_custom_kernel.asc")
configure_file("${KERNEL_SOURCE_FILE}" "${PROJECT_OUTPUT_DIR}/add_custom_kernel.asc" COPYONLY)

# 默认从环境变量读取 CANN 安装路径，也支持通过 cache 变量手动覆盖。
set(ASCEND_HOME_PATH_OVERRIDE "" CACHE PATH "Optional ASCEND_HOME_PATH override")
if(ASCEND_HOME_PATH_OVERRIDE)
  set(ASCEND_HOME_PATH "${ASCEND_HOME_PATH_OVERRIDE}")
else()
  set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
endif()

if(ASCEND_HOME_PATH)
  message(STATUS "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}")
else()
  message(WARNING "ASCEND_HOME_PATH is empty. Configure succeeds, but compilation requires a valid CANN toolkit path.")
endif()

if(COMPILABLE_ADD_BUILD_CUSTOM_OP)
  # GE 侧自定义算子交付件，供 ATC/GE 装载。
  # 这里将执行逻辑（custom_op.cpp）与 shape/type 推导注册（infershape.cpp）
  # 一并编入同一个 libcust_opapi.so，便于按单一交付件给 GE/ATC 使用。
  add_library(cust_opapi SHARED
    ge/custom_op.cpp
    ge/infershape.cpp
  )
  target_compile_options(cust_opapi PRIVATE ${COMMON_COMPILE_OPTIONS})
  target_compile_definitions(cust_opapi PRIVATE _GLIBCXX_USE_CXX11_ABI=0)

  if(ASCEND_HOME_PATH)
    target_include_directories(cust_opapi PRIVATE
      "${ASCEND_HOME_PATH}/include"
      "${ASCEND_HOME_PATH}/include/graph"
      "${ASCEND_HOME_PATH}/include/register"
      "${ASCEND_HOME_PATH}/include/external"
    )
    target_link_directories(cust_opapi PRIVATE "${ASCEND_HOME_PATH}/lib64")
    target_link_libraries(cust_opapi PRIVATE
      -Wl,--no-as-needed
      ascendcl
      acl_rtc
      lowering
      dl
      -Wl,--as-needed
    )
  endif()

  set_target_properties(cust_opapi PROPERTIES
    OUTPUT_NAME "cust_opapi"
    LIBRARY_OUTPUT_DIRECTORY "${PROJECT_OUTPUT_DIR}"
  )

  install(FILES "${KERNEL_SOURCE_FILE}"
    DESTINATION "${PROJECT_OUTPUT_DIR}"
  )

endif()

if(COMPILABLE_ADD_BUILD_IR_DEMO)
  # 构图程序：运行后在 output/ 目录下导出 single_add.air。
  add_executable(compilable_add_demo_ir
    ir/demo.cc
  )
  target_compile_options(compilable_add_demo_ir PRIVATE ${COMMON_COMPILE_OPTIONS})
  target_compile_definitions(compilable_add_demo_ir PRIVATE _GLIBCXX_USE_CXX11_ABI=0)

  if(ASCEND_HOME_PATH)
    target_include_directories(compilable_add_demo_ir PRIVATE
      "${ASCEND_HOME_PATH}/include"
      "${ASCEND_HOME_PATH}/include/graph"
      "${ASCEND_HOME_PATH}/include/external"
      "${ASCEND_HOME_PATH}/include/ge"
      "${ASCEND_HOME_PATH}/include/parser"
      "${ASCEND_HOME_PATH}/include/graph/op"
      "${ASCEND_HOME_PATH}/opp/built-in/op_proto/inc"
      "${CMAKE_SOURCE_DIR}/../../../tests/autofuse/framework/eager_style_graph_builder"
    )
    target_link_directories(compilable_add_demo_ir PRIVATE "${ASCEND_HOME_PATH}/lib64")
    target_link_libraries(compilable_add_demo_ir PRIVATE
      graph
      ge_compiler
      ascendcl
      graph_base
    )
  endif()

  set_target_properties(compilable_add_demo_ir PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()

if(COMPILABLE_ADD_BUILD_MODEL_EXEC)
  # ACL 执行程序：负责加载 add_model.om 并执行。
  add_executable(compilable_add_model_exec
    model_exec/main.cc
  )
  target_compile_options(compilable_add_model_exec PRIVATE ${COMMON_COMPILE_OPTIONS})
  target_compile_definitions(compilable_add_model_exec PRIVATE _GLIBCXX_USE_CXX11_ABI=0)

  if(ASCEND_HOME_PATH)
    target_include_directories(compilable_add_model_exec PRIVATE
      "${ASCEND_HOME_PATH}/include"
    )
    target_link_directories(compilable_add_model_exec PRIVATE "${ASCEND_HOME_PATH}/lib64")
    target_link_libraries(compilable_add_model_exec PRIVATE
      ascendcl
    )
  endif()

  set_target_properties(compilable_add_model_exec PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()
