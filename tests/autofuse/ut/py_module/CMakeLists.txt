find_package(Python3 REQUIRED COMPONENTS Interpreter Development)

file(GLOB_RECURSE CODEGEN_TEST_SRCS CONFIGURE_DEPENDS "*.cpp")
add_library(test_py_module OBJECT
        ${CODEGEN_TEST_SRCS}
)
target_link_libraries(test_py_module
    pyautofuse
    graph_base
    graph
    json
    Python3::Python
    GTest::gtest)
