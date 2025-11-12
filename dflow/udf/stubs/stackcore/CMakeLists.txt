if(EXISTS "${TOP_DIR}/abl/slog")
    message(STATUS "dir ${TOP_DIR}/abl/slog exists, no need use udf stackcore stub.")
    return()
endif() 

if (TARGET stackcore)
    message(STATUS "Target stackcore already exists, no need use udf stub.")
    return()
endif()

set_directory_properties(PROPERTIES COMPILE_OPTIONS "-std=c99;-Wall;-Wextra;-Wfloat-equal;-fno-common")

# target stackcore specific
set(SECCOMP_FILE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/)

add_library(stackcore SHARED
    ${SECCOMP_FILE_DIR}/stackcore_stub.c
)

target_link_libraries(stackcore PRIVATE
    $<BUILD_INTERFACE:intf_pub>
)