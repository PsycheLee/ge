add_e2e_test(test_load_zeros_like_store_codegen
    TILING load_zeros_like_store_codegen_tiling.cpp
    CODEGEN load_zeros_like_store_codegen.cpp 
    KERNEL_SRC
        load_zeros_like_store_kernel.cpp
        load_zeros_like_store_tiling.cpp
        load_zeros_like_store_tiling_data.h
    TEST_SRC test_e2e_load_zeros_like_store_expect_kernel.cpp)
