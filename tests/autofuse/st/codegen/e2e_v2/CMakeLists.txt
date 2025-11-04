set(CMAKE_PREFIX_PATH ${CMAKE_PREFIX_PATH} ${ASCEND_ROOT}/tools/tikicpulib/lib)
find_package(tikicpulib QUIET)

include(e2e.cmake)

add_library(e2e_v2_com SHARED
    ./e2e_load_abs_store.cpp
    ./e2e_load_scalar_abs_brc_store.cpp
    ./e2e_load_scalar_clip_store.cpp
    ./e2e_load_sub_store.cpp
    ./e2e_load_div_store.cpp
    ./e2e_load_scalar_sub_store.cpp
    ./e2e_load_scalar_div_store.cpp
    ./e2e_load_switch_scalar_sub_store.cpp
    )
target_link_libraries(e2e_v2_com PUBLIC
    -Wl,--no-as-needed
    ascir
    optimize
    codegen
    aihac_ir
    aihac_ir_register
    graph
    )
target_include_directories(e2e_v2_com PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    )

add_subdirectory(load_abs_store_expect_code)
add_subdirectory(load_scalar_abs_brc_store_expect_code)
add_subdirectory(load_scalar_clip_store_expect_code)
add_subdirectory(load_sub_store_expect_code)
add_subdirectory(load_div_store_expect_code)
add_subdirectory(load_scalar_sub_store_expect_code)
add_subdirectory(load_scalar_div_store_expect_code)
add_subdirectory(load_switch_scalar_sub_store_expect_code)