include(${METADEF_DIR}/graph/ascendc_ir/generator/generator.cmake)

add_library(ascir_builtin_ops SHARED
        v1/ascir_builtin_ops.cpp
        v2/ascir_builtin_ops.cpp
        ../reg_func/pow.cpp
        ../reg_func/pad.cpp
        ../reg_func/rsqrt.cpp
        ../reg_func/where.cpp
        ../reg_func/broadcast.cpp
        ../reg_func/clipbyvalue.cpp
        ../reg_func/compare.cpp
        ../reg_func/concat.cpp
        ../reg_func/div.cpp
        ../reg_func/gather.cpp
        ../reg_func/logical_and.cpp
        ../reg_func/logical_not.cpp
        ../reg_func/logical_or.cpp
        ../reg_func/sigmoid.cpp
        ../reg_func/sign.cpp
        ../reg_func/sub.cpp
        ../reg_func/truediv.cpp
        ../reg_func/isnan.cpp
        ../reg_func/tanh.cpp
        ../reg_func/zerosLike.cpp
        ../reg_func/reduce.cpp
        ../reg_func/cast.cpp
        ../reg_func/axpy.cpp
        ../reg_func/isfinite.cpp
        ../reg_func/default_reg_func.cpp
        ../reg_func/erf.cpp
        )

target_link_options(ascir_builtin_ops PRIVATE
        -rdynamic
        -Wl,-Bsymbolic
        -Wl,--exclude-libs,All
        )

target_link_libraries(ascir_builtin_ops PRIVATE aihac_ir_register ascend_protobuf)

target_include_directories(ascir_builtin_ops PRIVATE
        ../reg_func/default_reg_func.h
        ${METADEF_DIR}
        ${METADEF_DIR}/inc
        ${METADEF_DIR}/inc/graph
        ${METADEF_DIR}/inc/graph/ascendc_ir
        ${METADEF_DIR}/inc/external
        ${METADEF_DIR}/graph/ascendc_ir/generator
        #${METADEF_DIR}/graph/ascendc_ir/utils
        )

set(ops_header_dir ${CMAKE_BINARY_DIR}/ascir_builtin_ops)
set_target_properties(ascir_ops_header_generator PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${ops_header_dir})
message("ops_header_dir is " ${ops_header_dir}/ascir_ops.h)
ascir_generate(ascir_builtin_ops ${ops_header_dir} ${PROJECT_BINARY_DIR}/ascir/generator/libascir_builtin_ops.so ${ops_header_dir}/ascir_ops.h)

add_custom_target(ascir_builtin_ops_header ALL DEPENDS ${ops_header_dir}/ascir_ops.h)
add_library(ascir_ops_headers INTERFACE)
target_include_directories(ascir_ops_headers INTERFACE ${ops_header_dir})
add_dependencies(ascir_ops_headers ascir_builtin_ops_header)

################################################################################
target_sources(aihac_codegen PRIVATE
    v1/ascir_builtin_ops.cpp
    v2/ascir_builtin_ops.cpp
    ../reg_func/pow.cpp
    ../reg_func/pad.cpp
    ../reg_func/rsqrt.cpp
    ../reg_func/where.cpp
    ../reg_func/broadcast.cpp
    ../reg_func/clipbyvalue.cpp
    ../reg_func/compare.cpp
    ../reg_func/concat.cpp
    ../reg_func/div.cpp
    ../reg_func/gather.cpp
    ../reg_func/logical_and.cpp
    ../reg_func/logical_not.cpp
    ../reg_func/logical_or.cpp
    ../reg_func/sigmoid.cpp
    ../reg_func/sign.cpp
    ../reg_func/sub.cpp
    ../reg_func/truediv.cpp
    ../reg_func/isnan.cpp
    ../reg_func/tanh.cpp
    ../reg_func/zerosLike.cpp
    ../reg_func/reduce.cpp
    ../reg_func/cast.cpp
    ../reg_func/axpy.cpp
    ../reg_func/isfinite.cpp
    ../reg_func/default_reg_func.cpp
    ../reg_func/erf.cpp
)

target_include_directories(aihac_codegen PRIVATE
    ${METADEF_DIR}
    ${METADEF_DIR}/inc
    ${METADEF_DIR}/inc/graph
    ${METADEF_DIR}/inc/graph/ascendc_ir
    ${METADEF_DIR}/inc/external
    ${METADEF_DIR}/graph/ascendc_ir/generator
    ${ops_header_dir}
)
