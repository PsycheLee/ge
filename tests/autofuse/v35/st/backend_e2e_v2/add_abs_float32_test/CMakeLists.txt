backend_e2e_st_test(add_abs_float32_test
    CODEGEN add_abs_float32_backend_generator.cpp
    KERNEL_SRC
        add_abs_float32_test_kernel.cpp
        add_abs_float32_test_tiling.cpp
        autofuse_tiling_data.h
    TEST_SRC test_e2e_add_abs_float32_expect_kernel.cpp)
