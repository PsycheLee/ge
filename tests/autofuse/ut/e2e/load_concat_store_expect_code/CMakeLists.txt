add_e2e_test(test_load_concat_store_codegen
    TILING load_concat_store_codegen_tiling.cpp
    CODEGEN load_concat_store_codegen.cpp
    KERNEL_SRC
        load_concat_store_kernel.cpp
        load_concat_store_tiling.cpp
        load_concat_store_tiling_data.h
        load_concat_store_inter_axis_kernel.cpp
        load_concat_store_inter_axis_tiling.cpp
        load_concat_store_intermediate_axis_tiling_data.h
        load_concat_store_3d_last_axis_kernel.cpp
        load_concat_store_3d_last_axis_tiling.cpp
        load_concat_store_3d_last_axis_tiling_data.h
    TEST_SRC test_e2e_load_concat_store_expect_kernel.cpp)
