# CMake generated Testfile for 
# Source directory: /home/wuzheng/workspace/ge/tests/framework/ge_running_env/tests
# Build directory: /home/wuzheng/workspace/ge/tests/framework/ge_running_env/tests
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(ge_running_env_test "/home/wuzheng/workspace/ge/tests/framework/ge_running_env/tests/ge_running_env_test" "--gtest_output=xml:/home/wuzheng/workspace/ge/output/report/st/ge_running_env_test.xml")
set_tests_properties(ge_running_env_test PROPERTIES  LABELS "st;st_hetero;ge_running_env_test" _BACKTRACE_TRIPLES "/home/wuzheng/workspace/ge/tests/framework/ge_running_env/tests/CMakeLists.txt;31;add_test;/home/wuzheng/workspace/ge/tests/framework/ge_running_env/tests/CMakeLists.txt;0;")
add_test(test "/home/wuzheng/workspace/ge/tests/framework/ge_running_env/tests/ge_running_env_test")
set_tests_properties(test PROPERTIES  _BACKTRACE_TRIPLES "/home/wuzheng/workspace/ge/tests/framework/ge_running_env/tests/CMakeLists.txt;36;add_test;/home/wuzheng/workspace/ge/tests/framework/ge_running_env/tests/CMakeLists.txt;0;")
