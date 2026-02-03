set(ascendc_catlass_src
    catlass_matmul.h
    matmul/catlass_mat_mul_tiling_key.h
    catlass_batch_matmul.h
    )

set(generated_catlass_files)

foreach(header ${ascendc_catlass_src})
    get_filename_component(name_part ${header} NAME_WLE)
    set(str_header "${name_part}_str.h")
    add_custom_command(
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${str_header}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMAND cat ${header}
                | sed "'1i\\R\"===('"
                | sed "'$$a\\)===\"'"
                > ${CMAKE_CURRENT_BINARY_DIR}/${str_header}
        DEPENDS ${header}
    )
    list(APPEND generated_catlass_files ${CMAKE_CURRENT_BINARY_DIR}/${str_header})
endforeach()

add_custom_target(generated_catlass_files ALL DEPENDS ${generated_catlass_files})

add_library(ascendc_catlass_extend INTERFACE)
target_include_directories(ascendc_catlass_extend INTERFACE
    ${CMAKE_CURRENT_BINARY_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR})
add_dependencies(ascendc_catlass_extend generated_catlass_files)
