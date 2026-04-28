# CMake generated Testfile for 
# Source directory: /home/wuzheng/workspace/ge/tests/ge/ut/ge/runtime/fast_v2/engine/dvpp/dvpp_rtkernel
# Build directory: /home/wuzheng/workspace/ge/tests/ge/ut/ge/runtime/fast_v2/engine/dvpp/dvpp_rtkernel
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(ut_dvpp_runtime2_test "/home/wuzheng/workspace/ge/tests/ge/ut/ge/runtime/fast_v2/engine/dvpp/dvpp_rtkernel/ut_dvpp_runtime2_test" "--gtest_output=xml:/home/wuzheng/workspace/ge/output/report/ut/ut_dvpp_runtime2_test.xml")
set_tests_properties(ut_dvpp_runtime2_test PROPERTIES  LABELS "ut;ge_rt;ut_dvpp_runtime2_test" _BACKTRACE_TRIPLES "/home/wuzheng/workspace/ge/tests/ge/ut/ge/runtime/fast_v2/engine/dvpp/dvpp_rtkernel/CMakeLists.txt;47;add_test;/home/wuzheng/workspace/ge/tests/ge/ut/ge/runtime/fast_v2/engine/dvpp/dvpp_rtkernel/CMakeLists.txt;0;")
add_test(test "/home/wuzheng/workspace/ge/tests/ge/ut/ge/runtime/fast_v2/engine/dvpp/dvpp_rtkernel/ut_dvpp_runtime2_test")
set_tests_properties(test PROPERTIES  _BACKTRACE_TRIPLES "/home/wuzheng/workspace/ge/tests/ge/ut/ge/runtime/fast_v2/engine/dvpp/dvpp_rtkernel/CMakeLists.txt;52;add_test;/home/wuzheng/workspace/ge/tests/ge/ut/ge/runtime/fast_v2/engine/dvpp/dvpp_rtkernel/CMakeLists.txt;0;")
