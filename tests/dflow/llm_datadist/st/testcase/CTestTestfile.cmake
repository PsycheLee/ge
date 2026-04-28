# CMake generated Testfile for 
# Source directory: /home/wuzheng/workspace/ge/tests/dflow/llm_datadist/st/testcase
# Build directory: /home/wuzheng/workspace/ge/tests/dflow/llm_datadist/st/testcase
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(llm_engine_test "/home/wuzheng/workspace/ge/tests/dflow/llm_datadist/st/testcase/llm_engine_test" "--gtest_output=xml:/home/wuzheng/workspace/ge/output/report/st/llm_engine_test.xml")
set_tests_properties(llm_engine_test PROPERTIES  LABELS "st;st_hetero;llm_engine_test" _BACKTRACE_TRIPLES "/home/wuzheng/workspace/ge/tests/dflow/llm_datadist/st/testcase/CMakeLists.txt;71;add_test;/home/wuzheng/workspace/ge/tests/dflow/llm_datadist/st/testcase/CMakeLists.txt;0;")
