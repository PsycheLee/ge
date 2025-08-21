set(CMAKE_PREFIX_PATH ${CMAKE_PREFIX_PATH} ${ASCEND_ROOT}/tools/tikicpulib/lib)
find_package(tikicpulib QUIET)

include_directories(${CODE_ROOT_DIR}/tests/framework/share_graph/include)
include_directories(${CODE_ROOT_DIR}/tests/st/backend_e2e)
include(backend_e2e.cmake)

add_subdirectory(load_loop_mode_test)
add_subdirectory(add_abs_test)
add_subdirectory(concat_test)
add_subdirectory(continues_brc_test)
add_subdirectory(load_brc_test)
add_subdirectory(cast_abs_test)
add_subdirectory(cast_abs_int64_float_test)
