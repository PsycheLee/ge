set(METADEF_DIR ${TOP_DIR}/../base/metadef)
include(${METADEF_DIR}/graph/ascend_ir/generator/generator.cmake)

add_library(ascir_builtin_ops SHARED ascir_builtin_ops.cpp)
target_link_options(ascir_builtin_ops PRIVATE
        -rdynamic
        -Wl,-Bsymbolic
        -Wl,--exclude-libs,All
        )
target_link_libraries(ascir_builtin_ops PRIVATE aihac_ir_register)
target_include_directories(ascir_builtin_ops PRIVATE
        ${METADEF_DIR}
        ${METADEF_DIR}/inc
        ${METADEF_DIR}/inc/graph
        ${METADEF_DIR}/inc/graph/ascend_ir
        ${METADEF_DIR}/inc/external
        ${METADEF_DIR}/graph/ascend_ir/generator
        )

set(ops_header_dir ${CMAKE_BINARY_DIR}/ascir_builtin_ops)
set_target_properties(ascir_ops_header_generator PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${ops_header_dir})
message("ops_header_dir is " ${ops_header_dir}/ascir_ops.h)
ascir_generate(ascir_builtin_ops ${ops_header_dir} ${CMAKE_BINARY_DIR}/ascir/generator/libascir_builtin_ops.so ${ops_header_dir}/ascir_ops.h)

add_custom_target(ascir_builtin_ops_header ALL DEPENDS ${ops_header_dir}/ascir_ops.h)

if(DEFINED RUN_TEST_ATT)
add_library(ascir_ops_headers INTERFACE)
target_include_directories(ascir_ops_headers INTERFACE ${ops_header_dir})
add_dependencies(ascir_ops_headers ascir_builtin_ops_header)
endif ()
