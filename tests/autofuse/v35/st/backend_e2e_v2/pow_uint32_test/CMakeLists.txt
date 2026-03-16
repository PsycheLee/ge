backend_e2e_st_test(pow_uint32_test
    CODEGEN pow_uint32_backend_generate.cpp
    KERNEL_SRC
        pow_uint32_test_kernel.cpp
        pow_uint32_test_tiling.cpp
        autofuse_tiling_data.h
    TEST_SRC test_e2e_pow_uint32_expect_kernel.cpp)
