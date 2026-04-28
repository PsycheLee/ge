# CMake generated Testfile for 
# Source directory: /home/wuzheng/workspace/ge/tests/ge/st/testcase
# Build directory: /home/wuzheng/workspace/ge/tests/ge/st/testcase
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(test "/home/wuzheng/workspace/ge/tests/ge/st/testcase/graph_engine_test")
set_tests_properties(test PROPERTIES  _BACKTRACE_TRIPLES "/home/wuzheng/workspace/ge/tests/ge/st/testcase/CMakeLists.txt;277;add_test;/home/wuzheng/workspace/ge/tests/ge/st/testcase/CMakeLists.txt;0;")
subdirs("fast_runtime_v2")
subdirs("fast_runtime_v2/dvpp/dvpp_rtkernel")
subdirs("autofuse")
