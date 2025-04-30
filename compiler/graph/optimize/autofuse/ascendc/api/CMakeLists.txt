set(ascendc_api_extend_src
    utils.h
    reduce.h
    reduce_prod.h
    duplicate.h
    broadcast.h
    compare.h
    clipbyvalue.h
    pow.h
    where.h
    concat.h
    sigmoid.h
    scalar_div.h
    rsqrt.h
    logical_not.h
    logical.h
    isnan.h
    sign.h
    datacopy.h
    isfinite.h
    reduce_init.h
    cast.h
    reciprocal.h
    bitwise_and.h
    gather.h
    )
add_custom_command(OUTPUT ascendc_api_extend_text.h
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMAND cat ${ascendc_api_extend_src}
            | sed "'1i\\R\"===('" | sed "'$$a\\)===\"'"
            > ${CMAKE_CURRENT_BINARY_DIR}/ascendc_api_extend_text.h
    DEPENDS ${ascendc_api_extend_src}
    )

add_custom_target(ascendc_api_extend_text ALL DEPENDS ascendc_api_extend_text.h)
add_library(ascendc_api_extend INTERFACE)
target_include_directories(ascendc_api_extend INTERFACE
    ${CMAKE_CURRENT_BINARY_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR})
add_dependencies(ascendc_api_extend ascendc_api_extend_text)
