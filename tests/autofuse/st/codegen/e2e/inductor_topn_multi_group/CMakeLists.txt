add_codegen_e2e_st_test(inductor_topn_multi_group
    TILING inductor_topn_multi_group_tiling.cpp
    CODEGEN inductor_topn_multi_group_codegen.cpp
    KERNEL_SRC
        inductor_topn_multi_group_kernel.cpp
        inductor_topn_multi_group_tiling.cpp
        autofuse_tiling_data.h
    TEST_SRC test_e2e_inductor_topn_multi_group.cpp)
