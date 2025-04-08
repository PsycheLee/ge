set(METADEF_DIR ${TOP_DIR}/../base/metadef)
include(${METADEF_DIR}/graph/ascend_ir/generator/generator.cmake)

add_library(ascir_custom_ops SHARED ascir_builtin_ops.cpp)
target_link_options(ascir_custom_ops PRIVATE
        -rdynamic
        -Wl,-Bsymbolic
        -Wl,--exclude-libs,All
        )
target_link_libraries(ascir_custom_ops PRIVATE aihac_ir_register)
target_include_directories(ascir_custom_ops PRIVATE
        ${METADEF_DIR}
        ${METADEF_DIR}/inc
        ${METADEF_DIR}/inc/graph
        ${METADEF_DIR}/inc/graph/ascend_ir
        ${METADEF_DIR}/inc/external
        ${METADEF_DIR}/graph/ascend_ir/generator
        )

set(custom_ops_header_dir ${CMAKE_BINARY_DIR}/att/ascir_builtin_ops)
set_target_properties(ascir_ops_header_generator PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${custom_ops_header_dir})
ascir_generate(ascir_custom_ops ${custom_ops_header_dir} ${CMAKE_BINARY_DIR}/att/ascir/generator/libascir_custom_ops.so ${custom_ops_header_dir}/ascir_ops.h)

add_custom_target(ascir_custom_ops_header ALL DEPENDS ${custom_ops_header_dir}/ascir_ops.h)

add_library(ascir_custom_ops_headers INTERFACE)
target_include_directories(ascir_custom_ops_headers INTERFACE ${custom_ops_header_dir})
add_dependencies(ascir_custom_ops_headers ascir_custom_ops_header)