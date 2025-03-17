include(e2e.cmake)

add_library(e2e SHARED
    ./e2e_load_abs_store.cpp
    ./e2e_load_sub_store.cpp
    ./e2e_softmax.cpp
    ./e2e_broadcast.cpp
    ./e2e_rmax.cpp
    ./e2e_constant_load_gt_store.cpp
    ./e2e_multi_vectorize_axis.cpp
    ./e2e_rmin.cpp
    ./e2e_load_concat_store.cpp
    ./e2e_rmean.cpp
    ./e2e_constant_load_le_store.cpp
    ./e2e_load_zeros_like_store.cpp
    )
target_link_libraries(e2e PUBLIC
    ascir
    optimize
    codegen
    aihac_ir
    aihac_ir_register
    ascgen_common
    graph
    )
target_include_directories(e2e PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    )

add_library(test_e2e OBJECT
    test_e2e_load_abs_store.cpp
    test_e2e_load_sub_store.cpp
    test_e2e_softmax.cpp
    test_e2e_constant_load_gt_store.cpp
    )
target_link_libraries(test_e2e
    e2e
    json
    GTest::gtest
    )

set(CMAKE_PREFIX_PATH ${CMAKE_PREFIX_PATH} ${ASCEND_ROOT}/tools/tikicpulib/lib)
find_package(tikicpulib QUIET)
string(REGEX MATCH "NOTFOUND$" tikicpulib_not_found "${tikicpulib_DIR}")
if("${tikicpulib_not_found}" STREQUAL "NOTFOUND")
    message(WARNING "tikicpulib not found, skip e2e calculate testcase.")
else()
    add_subdirectory(load_abs_store_expect_code)
    add_subdirectory(load_sub_store_expect_code)
    add_subdirectory(load_broadcast_store_expect_code)
    add_subdirectory(load_broadcast_axis_s1_store_expect_code)
    add_subdirectory(load_rmax_store)
    add_subdirectory(constant_load_gt_store_expect_code)
    add_subdirectory(tail_process_z0_split_t_b)
    add_subdirectory(broadcast_merge_axis)
    add_subdirectory(load_multi_axis_store)
    add_subdirectory(load_broadcast_multi_axis_store_expect_code)
    add_subdirectory(load_rmin_store)
    add_subdirectory(load_concat_store_expect_code)
    add_subdirectory(load_rmean_store)
    add_subdirectory(constant_load_le_store_expect_code)
    add_subdirectory(load_zeros_like_store_expect_code)
endif()
