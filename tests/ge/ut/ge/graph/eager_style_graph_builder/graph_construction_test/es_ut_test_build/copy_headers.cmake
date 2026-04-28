# Auto-generated script for copying headers
file(GLOB H_FILES "/home/wuzheng/workspace/ge/tests/ge/ut/ge/graph/eager_style_graph_builder/graph_construction_test/es_ut_test_build/generated_code/*.h")
foreach(h_file ${H_FILES})
    get_filename_component(filename ${h_file} NAME)
    # 使用 configure_file 替代 COPY_FILE (兼容 CMake 3.16)
    configure_file(${h_file} "/home/wuzheng/workspace/ge/tests/ge/ut/ge/graph/eager_style_graph_builder/graph_construction_test/output/include/es_ut_test/${filename}" COPYONLY)
    message(STATUS "Copied header: ${filename}")
endforeach()
