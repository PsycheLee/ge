# CMake generated Testfile for 
# Source directory: /home/wuzheng/workspace/ge/tests/ge/ut/common/graph
# Build directory: /home/wuzheng/workspace/ge/tests/ge/ut/common/graph
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(ut_libgraph "/home/wuzheng/workspace/ge/tests/ge/ut/common/graph/ut_libgraph" "--gtest_output=xml:/home/wuzheng/workspace/ge/output/report/ut/ut_libgraph.xml")
set_tests_properties(ut_libgraph PROPERTIES  LABELS "ut;ge_common;ut_libgraph" _BACKTRACE_TRIPLES "/home/wuzheng/workspace/ge/tests/ge/ut/common/graph/CMakeLists.txt;68;add_test;/home/wuzheng/workspace/ge/tests/ge/ut/common/graph/CMakeLists.txt;0;")
