add_library(ascendc_runtime_obj OBJECT IMPORTED)
set_target_properties(ascendc_runtime_obj PROPERTIES
    IMPORTED_OBJECTS "/home/hugo/code/ge_open/examples/custom_op/torch_ascendc_add_custom/cmake-build-default/ascendc_runtime.cpp.o;/home/hugo/code/ge_open/examples/custom_op/torch_ascendc_add_custom/cmake-build-default/aicpu_rt.cpp.o;/home/hugo/code/ge_open/examples/custom_op/torch_ascendc_add_custom/cmake-build-default/ascendc_elf_tool.c.o"
)
