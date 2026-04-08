backend_e2e_st_test(truediv_test
    CODEGEN truediv_backend_generate.cpp
    KERNEL_SRC
        truediv_test_kernel.cpp
        truediv_test_tiling.cpp
        autofuse_tiling_data.h
    TEST_SRC test_e2e_truediv_expect_kernel.cpp)
