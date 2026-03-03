# Auto-generated script for copying whl files
file(GLOB WHL_FILES "/home/zhanjun/workspace/opensource/ge_new/ge/tests/framework/eager_style_graph_builder/build/es_ge_test_build/python_package/dist/*.whl")
foreach(whl_file ${WHL_FILES})
    get_filename_component(filename ${whl_file} NAME)
    # 使用 configure_file 替代 COPY_FILE (兼容 CMake 3.16)
    configure_file(${whl_file} "/home/zhanjun/workspace/opensource/ge_new/ge/tests/framework/eager_style_graph_builder/build/es_output/whl/${filename}" COPYONLY)
    message(STATUS "Copied wheel: ${filename}")
endforeach()
