# Auto-generated script for copying whl files
file(GLOB WHL_FILES "/home/wuzheng/workspace/ge/tests/ge/ut/ge/graph/eager_style_graph_builder/graph_construction_test/es_ut_test_build/python_package/dist/*.whl")
foreach(whl_file ${WHL_FILES})
    get_filename_component(filename ${whl_file} NAME)
    # 使用 configure_file 替代 COPY_FILE (兼容 CMake 3.16)
    configure_file(${whl_file} "/home/wuzheng/workspace/ge/tests/ge/ut/ge/graph/eager_style_graph_builder/graph_construction_test/output/whl/${filename}" COPYONLY)
    message(STATUS "Copied wheel: ${filename}")
endforeach()
