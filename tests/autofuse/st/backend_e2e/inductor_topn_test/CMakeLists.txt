backend_e2e_st_test(inductor_topn_test
    CODEGEN inductor_topn_backend_generate.cpp
    KERNEL_SRC
        inductor_topn_kernel.cpp
        autofuse_tiling_data.h
        inductor_topn_tiling.cpp
    TEST_SRC test_e2e_inductor_topn_expect_kernel.cpp)
