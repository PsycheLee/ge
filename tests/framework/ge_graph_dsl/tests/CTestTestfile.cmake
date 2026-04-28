# CMake generated Testfile for 
# Source directory: /home/wuzheng/workspace/ge/tests/framework/ge_graph_dsl/tests
# Build directory: /home/wuzheng/workspace/ge/tests/framework/ge_graph_dsl/tests
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(ge_graph_dsl_test "/home/wuzheng/workspace/ge/tests/framework/ge_graph_dsl/tests/ge_graph_dsl_test" "--gtest_output=xml:/home/wuzheng/workspace/ge/output/report/st/ge_graph_dsl_test.xml")
set_tests_properties(ge_graph_dsl_test PROPERTIES  LABELS "st;st_hetero;ge_graph_dsl_test" _BACKTRACE_TRIPLES "/home/wuzheng/workspace/ge/tests/framework/ge_graph_dsl/tests/CMakeLists.txt;30;add_test;/home/wuzheng/workspace/ge/tests/framework/ge_graph_dsl/tests/CMakeLists.txt;0;")
add_test(test "/home/wuzheng/workspace/ge/tests/framework/ge_graph_dsl/tests/ge_graph_dsl_test")
set_tests_properties(test PROPERTIES  _BACKTRACE_TRIPLES "/home/wuzheng/workspace/ge/tests/framework/ge_graph_dsl/tests/CMakeLists.txt;35;add_test;/home/wuzheng/workspace/ge/tests/framework/ge_graph_dsl/tests/CMakeLists.txt;0;")
