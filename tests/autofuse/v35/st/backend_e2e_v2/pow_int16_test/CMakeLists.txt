backend_e2e_st_test(pow_int16_test
    CODEGEN pow_int16_backend_generate.cpp
    KERNEL_SRC
        pow_int16_test_kernel.cpp
        pow_int16_test_tiling.cpp
        autofuse_tiling_data.h
    TEST_SRC test_e2e_pow_int16_expect_kernel.cpp)
