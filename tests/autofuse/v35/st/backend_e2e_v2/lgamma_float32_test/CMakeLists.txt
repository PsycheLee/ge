backend_e2e_st_test(lgamma_float32_test
    CODEGEN lgamma_float32_backend_generator.cpp
    KERNEL_SRC
        lgamma_float32_test_kernel.cpp
        lgamma_float32_test_tiling.cpp
        autofuse_tiling_data.h
    TEST_SRC test_e2e_lgamma_float32_expect_kernel.cpp)
