# Auto-generated script for copying Python files
file(GLOB PY_FILES "/home/wuzheng/workspace/ge/tests/ge/ut/ge/graph/eager_style_graph_builder/graph_construction_test/es_ut_test_build/generated_code/*.py")
foreach(py_file ${PY_FILES})
    get_filename_component(filename ${py_file} NAME)
    # 使用 configure_file 替代 COPY_FILE (兼容 CMake 3.16)
    configure_file(${py_file} "/home/wuzheng/workspace/ge/tests/ge/ut/ge/graph/eager_style_graph_builder/graph_construction_test/es_ut_test_build/python_package/es_ut_test/${filename}" COPYONLY)
    message(STATUS "Copied: ${filename}")
endforeach()
