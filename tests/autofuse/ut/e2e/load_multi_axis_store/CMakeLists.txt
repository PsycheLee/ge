add_e2e_test(test_load_multi_axis_store_codegen
    TILING load_multi_axis_store_codegen_tiling.cpp
    CODEGEN load_multi_axis_store_codegen.cpp
    KERNEL_SRC
        load_multi_axis_store_kernel.cpp
        load_multi_axis_store_tiling.cpp
        load_multi_axis_store_tiling.h
    TEST_SRC test_load_multi_axis_store_kernel.cpp)

