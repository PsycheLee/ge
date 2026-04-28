# CMake generated Testfile for 
# Source directory: /home/wuzheng/workspace/ge/tests/ge/st/testcase/autofuse
# Build directory: /home/wuzheng/workspace/ge/tests/ge/st/testcase/autofuse
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(autofuse_test "/home/wuzheng/workspace/ge/tests/ge/st/testcase/autofuse/autofuse_test" "--gtest_output=xml:/home/wuzheng/workspace/ge/output/report/st/autofuse_test.xml")
set_tests_properties(autofuse_test PROPERTIES  LABELS "st;st_hetero;autofuse_test" _BACKTRACE_TRIPLES "/home/wuzheng/workspace/ge/tests/ge/st/testcase/autofuse/CMakeLists.txt;81;add_test;/home/wuzheng/workspace/ge/tests/ge/st/testcase/autofuse/CMakeLists.txt;0;")
add_test(test "/home/wuzheng/workspace/ge/tests/ge/st/testcase/autofuse/autofuse_test")
set_tests_properties(test PROPERTIES  _BACKTRACE_TRIPLES "/home/wuzheng/workspace/ge/tests/ge/st/testcase/autofuse/CMakeLists.txt;86;add_test;/home/wuzheng/workspace/ge/tests/ge/st/testcase/autofuse/CMakeLists.txt;0;")
