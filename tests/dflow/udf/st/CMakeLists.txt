set(LOCAL_STUB_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/../stub/slog_stub.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../stub/mmpa_stub.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/stub/udf_stub.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/utils/udf_utils.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/stub/flow_func_stub.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/stub/flow_func_multi_in_out.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/stub/flow_func_call_nn.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/stub/multi_flow_func_stub.cpp
)

set(BUILT_IN_LOCAL_STUB_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/../builtin_stub/hal_stub.cpp
)

add_subdirectory(testcase/built_in/)
add_subdirectory(testcase/udf_executor/)
