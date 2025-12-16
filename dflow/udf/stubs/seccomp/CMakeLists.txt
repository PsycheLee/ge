cmake_minimum_required(VERSION 3.5)
project(seccomp_stub)

set_directory_properties(PROPERTIES COMPILE_OPTIONS "-std=c99;-Wall;-Wextra;-Wfloat-equal;-fno-common")

# target libseccomp stub specific
set(SECCOMP_FILE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/)
add_library(seccomp_stub SHARED
    ${SECCOMP_FILE_DIR}/seccomp_stub.c
)

set_target_properties(seccomp_stub PROPERTIES
    INTERFACE_LINK_LIBRARIES "seccomp_headers"
    OUTPUT_NAME "seccomp"
    SOVERSION 2)

target_link_libraries(seccomp_stub PRIVATE
    $<BUILD_INTERFACE:intf_pub>
    $<BUILD_INTERFACE:seccomp_headers>
)