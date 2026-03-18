backend_e2e_st_test(rshift_uint64_test
    CODEGEN rshift_uint64_backend_generate.cpp
    KERNEL_SRC
        rshift_uint64_test_kernel.cpp
        rshift_uint64_test_tiling.cpp
        autofuse_tiling_data.h
    TEST_SRC test_e2e_rshift_uint64_expect_kernel.cpp)
