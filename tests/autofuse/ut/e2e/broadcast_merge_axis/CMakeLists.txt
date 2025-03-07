add_e2e_test(test_broadcast_merge_axis_codegen
    TILING broadcast_merge_axis_codegen_tiling.cpp
    CODEGEN broadcast_merge_axis_codegen.cpp 
    KERNEL_SRC
        broadcast_merge_axis_kernel.cpp
        broadcast_merge_axis_tiling.cpp
        broadcast_merge_axis_tiling_data.h
    TEST_SRC test_broadcast_merge_axis.cpp)

