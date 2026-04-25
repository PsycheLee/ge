backend_e2e_st_test(inductor_topn_concat_test
    CODEGEN inductor_topn_concat_backend_generate.cpp
    KERNEL_SRC
        autofuse_tiling_data.h
        inductor_topn_concat_tiling.cpp
    TEST_SRC test_e2e_inductor_topn_concat_expect_kernel.cpp)
