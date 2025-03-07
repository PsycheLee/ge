add_e2e_test(test_load_rmin_store_codegen
    TILING load_rmin_store_codegen_tiling.cpp
    CODEGEN load_rmin_store_codegen.cpp
    KERNEL_SRC
        load_rmin_store_kernel.cpp
        load_rmin_store_tiling.cpp
        load_rmin_store_tiling.h
    TEST_SRC test_load_rmin_store_kernel.cpp)

