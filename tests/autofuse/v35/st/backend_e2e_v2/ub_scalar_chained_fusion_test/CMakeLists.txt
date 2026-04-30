backend_e2e_st_test(ub_scalar_chained_fusion_test
    CODEGEN ub_scalar_chained_fusion_backend_generate.cpp
    KERNEL_SRC
        ub_scalar_chained_fusion_test_kernel.cpp
        ub_scalar_chained_fusion_test_tiling.cpp
        autofuse_tiling_data.h
    TEST_SRC test_e2e_ub_scalar_chained_fusion_expect_kernel.cpp)