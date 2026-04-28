# CMake generated Testfile for 
# Source directory: /home/wuzheng/workspace/ge/tests/dflow/runner/st/testcase
# Build directory: /home/wuzheng/workspace/ge/tests/dflow/runner/st/testcase
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(test "/home/wuzheng/workspace/ge/tests/dflow/runner/st/testcase/helper_runtime_test")
set_tests_properties(test PROPERTIES  _BACKTRACE_TRIPLES "/home/wuzheng/workspace/ge/tests/dflow/runner/st/testcase/CMakeLists.txt;101;add_test;/home/wuzheng/workspace/ge/tests/dflow/runner/st/testcase/CMakeLists.txt;0;")
add_test(helper_runtime_test "/home/wuzheng/workspace/ge/tests/dflow/runner/st/testcase/helper_runtime_test" "--gtest_output=xml:/home/wuzheng/workspace/ge/output/report/st/helper_runtime_test.xml")
set_tests_properties(helper_runtime_test PROPERTIES  LABELS "st;st_dflow;helper_runtime_test" _BACKTRACE_TRIPLES "/home/wuzheng/workspace/ge/tests/dflow/runner/st/testcase/CMakeLists.txt;103;add_test;/home/wuzheng/workspace/ge/tests/dflow/runner/st/testcase/CMakeLists.txt;0;")
