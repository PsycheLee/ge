cmake_minimum_required(VERSION 3.5)
project(seccomp_stub)

set_directory_properties(PROPERTIES COMPILE_OPTIONS "-std=c99;-Wall;-Wextra;-Wfloat-equal;-fno-common")

# target libseccomp stub specific
set(SECCOMP_FILE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/)
add_library(seccomp_stub SHARED
    ${SECCOMP_FILE_DIR}/seccomp_stub.c
)

set_target_properties(seccomp_stub PROPERTIES
    OUTPUT_NAME "seccomp"
    SOVERSION 2)

target_include_directories(seccomp_stub PRIVATE
    ${SECCOMP_FILE_DIR}
    /usr/local/include
)
target_link_libraries(seccomp_stub PRIVATE
    $<BUILD_INTERFACE:intf_pub>
)