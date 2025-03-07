add_e2e_test(test_tail_process_z0_split_t_b_codegen
    TILING tail_process_z0_split_t_b_codegen_tiling.cpp
    CODEGEN tail_process_z0_split_t_b_codegen.cpp
    KERNEL_SRC
        load_abs_store_kernel.cpp
        load_abs_store_tiling.cpp
        load_abs_store_tiling_data.h
    TEST_SRC test_e2e_tail_process_z0_split_t_b_kernel.cpp)