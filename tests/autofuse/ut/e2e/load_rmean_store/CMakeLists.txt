add_e2e_test(test_load_rmean_store_codegen
    TILING load_rmean_store_codegen_tiling.cpp
    CODEGEN load_rmean_store_codegen.cpp
    KERNEL_SRC
        load_rmean_store_kernel.cpp
        load_rmean_store_tiling.cpp
        load_rmean_store_tiling.h
    TEST_SRC test_load_rmean_store_kernel.cpp)

