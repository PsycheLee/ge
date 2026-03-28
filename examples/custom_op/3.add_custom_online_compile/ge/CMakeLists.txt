cmake_minimum_required(VERSION 3.5.1)
project(custom_op_sample)

set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})

set(INCLUDE_DIR ${ASCEND_PATH}/include)

aux_source_directory(${PROJECT_SOURCE_DIR}/src SRC_LIST)

set(common_compile_options
        -std=c++17
        -Wall
)

set(common_compile_definitions
        _GLIBCXX_USE_CXX11_ABI=0
)
message(STATUS "ASCEND_PATH: ${ASCEND_PATH}")

############ libcust_opapi.so ############
add_library(${PROJECT_NAME} SHARED ${SRC_LIST})

# 固定.so名字
set_target_properties(${PROJECT_NAME} PROPERTIES
        OUTPUT_NAME cust_opapi
)
target_compile_options(${PROJECT_NAME} PRIVATE
        ${common_compile_options}
)

target_compile_definitions(${PROJECT_NAME} PRIVATE
        ${common_compile_definitions}
)


target_include_directories(${PROJECT_NAME} PRIVATE
        ${INCLUDE_DIR}
        ${INCLUDE_DIR}/graph
        ${INCLUDE_DIR}/register
        ${INCLUDE_DIR}/external
)

target_link_options(${PROJECT_NAME} PRIVATE
)

target_link_directories(${PROJECT_NAME} PRIVATE
        ${ASCEND_PATH}/lib64/
)

target_link_libraries(${PROJECT_NAME} PRIVATE
        -Wl,--no-as-needed
        ascendcl
        lowering
        -Wl,--as-needed
)
set(CUSTOM_INSTALL_PATH ${CMAKE_SOURCE_DIR}/build_out)
set(OPS_INFO_PATH ${CMAKE_SOURCE_DIR}/src)

install(
        TARGETS ${PROJECT_NAME}
        DESTINATION ${CUSTOM_INSTALL_PATH}
)

set(MY_PROJECT_NAME ${PROJECT_NAME})
set(MY_CUSTOM_INSTALL_PATH ${CUSTOM_INSTALL_PATH})

install(CODE "
    message(STATUS \"\")
    message(STATUS \"===================================================\")
    message(STATUS \"Installation of ${MY_PROJECT_NAME} completed!\")
    message(STATUS \"Generated files are:\")
    message(STATUS \"  ${MY_CUSTOM_INSTALL_PATH}/libcust_opapi.so\")
    message(STATUS \"Please set environment variables:\")
    message(STATUS \"  export ASCEND_CUSTOM_OPP_PATH=${MY_CUSTOM_INSTALL_PATH}:\$ASCEND_CUSTOM_OPP_PATH\")
")