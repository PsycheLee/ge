# CMake generated Testfile for 
# Source directory: /home/wuzheng/workspace/ge/tests/ge/ut/ge/runtime/fast_v2
# Build directory: /home/wuzheng/workspace/ge/tests/ge/ut/ge/runtime/fast_v2
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(ut_fast_runtime2_test "/home/wuzheng/workspace/ge/tests/ge/ut/ge/runtime/fast_v2/ut_fast_runtime2_test" "--gtest_output=xml:/home/wuzheng/workspace/ge/output/report/ut/ut_fast_runtime2_test.xml")
set_tests_properties(ut_fast_runtime2_test PROPERTIES  LABELS "ut;ge_rt;ut_fast_runtime2_test" _BACKTRACE_TRIPLES "/home/wuzheng/workspace/ge/tests/ge/ut/ge/runtime/fast_v2/CMakeLists.txt;95;add_test;/home/wuzheng/workspace/ge/tests/ge/ut/ge/runtime/fast_v2/CMakeLists.txt;0;")
add_test(test "/home/wuzheng/workspace/ge/tests/ge/ut/ge/runtime/fast_v2/ut_fast_runtime2_test")
set_tests_properties(test PROPERTIES  _BACKTRACE_TRIPLES "/home/wuzheng/workspace/ge/tests/ge/ut/ge/runtime/fast_v2/CMakeLists.txt;100;add_test;/home/wuzheng/workspace/ge/tests/ge/ut/ge/runtime/fast_v2/CMakeLists.txt;0;")
