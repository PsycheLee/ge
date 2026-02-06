backend_e2e_st_test(skill_demo_test
    CODEGEN skill_demo_backend_generator.cpp
    KERNEL_SRC
        skill_demo_test_kernel.cpp
        skill_demo_test_tiling.cpp
        autofuse_tiling_data.h
    TEST_SRC test_e2e_skill_demo_expect_kernel.cpp)
