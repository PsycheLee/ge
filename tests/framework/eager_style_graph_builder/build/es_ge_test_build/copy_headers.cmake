# Auto-generated script for copying headers
file(GLOB H_FILES "/home/gengc/code/open_source/ge_1226_open_source/tests/framework/eager_style_graph_builder/build/es_ge_test_build/generated_code/*.h")
foreach(h_file ${H_FILES})
    get_filename_component(filename ${h_file} NAME)
    # 使用 configure_file 替代 COPY_FILE (兼容 CMake 3.16)
    configure_file(${h_file} "/home/gengc/code/open_source/ge_1226_open_source/tests/framework/eager_style_graph_builder/build/es_output/include/es_ge_test/${filename}" COPYONLY)
    message(STATUS "Copied header: ${filename}")
endforeach()
