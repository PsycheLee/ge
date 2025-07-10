set(CMAKE_PREFIX_PATH ${CMAKE_PREFIX_PATH} ${ASCEND_ROOT}/tools/tikicpulib/lib)
find_package(tikicpulib QUIET)

include_directories(${CODE_ROOT_DIR}/tests/framework/share_graph/include)
include_directories(${CODE_ROOT_DIR}/tests/st/backend_e2e)
include(backend_e2e.cmake)

add_subdirectory(add_abs_test)
add_subdirectory(scalar_float_inf_test)
add_subdirectory(add_gelu_test)
add_subdirectory(compare_test)
add_subdirectory(compare_x2_tensor_test)
add_subdirectory(compare_x2_tensor_int32_test)
add_subdirectory(compare_x2_tensor_int64_eq_test)
add_subdirectory(compare_x2_tensor_int64_gt_test)
add_subdirectory(add_neg_test)
add_subdirectory(load_to_store_and_abs_test)
add_subdirectory(concat_all_aligned_test)

