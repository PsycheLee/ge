```
backend_e2e_st_test({case_name}_test
    CODEGEN {case_name}_backend_generator.cpp
    KERNEL_SRC
        {case_name}_test_kernel.cpp
        {case_name}_test_tiling.cpp
        autofuse_tiling_data.h
    TEST_SRC test_e2e_{case_name}_expect_kernel.cpp)
```

