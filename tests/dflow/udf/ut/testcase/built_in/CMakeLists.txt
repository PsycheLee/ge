set(BASE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(SRC_PATH ${TOP_DIR}/ace/hiva/fwk/udf)

set(proto_src_files
    ${SRC_PATH}/proto/ff_udf_attr.proto
    ${SRC_PATH}/proto/ff_udf_def.proto
    ${SRC_PATH}/proto/ff_deployer.proto
    ${SRC_PATH}/proto/ff_dynamic_sched.proto
    ${SRC_PATH}/proto/ff_dump_data.proto
)

protobuf_generate(udf_exe PROTO_SRCS PROTO_HDRS ${proto_src_files})

set(LOCAL_UDF_EXECUTOR_SRC_FILES
    ${SRC_PATH}/flow_func/flow_func_manager.cpp
    ${SRC_PATH}/flow_func/flow_func_config_manager.cpp
    ${SRC_PATH}/flow_func/flow_func_context.cpp
    ${SRC_PATH}/flow_func/flow_func_run_context.cpp
    ${SRC_PATH}/flow_func/flow_func_processor.cpp
    ${SRC_PATH}/flow_func/async_executor.cpp
    ${SRC_PATH}/flow_func/flow_func_dumper.cpp
    ${SRC_PATH}/flow_func/flow_func_params.cpp
    ${SRC_PATH}/flow_func/single_func_wrapper.cpp
    ${SRC_PATH}/flow_func/multi_func_wrapper.cpp
    ${SRC_PATH}/flow_func/mbuf_flow_msg.cpp
    ${SRC_PATH}/flow_func/mbuf_flow_msg_queue.cpp
    ${SRC_PATH}/flow_func/flow_func_helper.cpp
    ${SRC_PATH}/flow_func/out_options.cpp
    ${SRC_PATH}/flow_func/flow_func_statistic.cpp
    ${SRC_PATH}/model/attr_value_impl.cpp
    ${SRC_PATH}/model/flow_func_model.cpp
    ${SRC_PATH}/common/data_utils.cpp
    ${SRC_PATH}/config/global_config.cpp
    ${SRC_PATH}/execute/flow_func_thread_pool.cpp
    ${SRC_PATH}/execute/flow_func_executor.cpp
    ${SRC_PATH}/execute/flow_func_drv_manager.cpp
    ${SRC_PATH}/execute/flow_model_impl.cpp
    ${SRC_PATH}/execute/memory_statistic_manager.cpp
    ${SRC_PATH}/execute/npu_sched_processor.cpp
    ${SRC_PATH}/execute/main.cpp
    ${SRC_PATH}/reader_writer/mbuf_reader.cpp
    ${SRC_PATH}/reader_writer/mbuf_writer.cpp
    ${SRC_PATH}/reader_writer/queue_wrapper.cpp
    ${SRC_PATH}/reader_writer/proxy_queue_wrapper.cpp
    ${SRC_PATH}/reader_writer/data_aligner.cpp
    ${SRC_PATH}/flow_func/flow_func_timer.cpp
    ${SRC_PATH}/flow_func/ascend_string.cpp
    ${SRC_PATH}/flow_func/logger/flow_func_logger_impl.cpp
    ${SRC_PATH}/flow_func/logger/flow_func_logger_manager.cpp
    ${SRC_PATH}/flow_func/logger/flow_func_logger_flow_control.cpp
    ${SRC_PATH}/stubs/seccomp/seccomp_stub.c
    ${SRC_PATH}/toolchain/dump/udf_dump_manager.cpp
    ${SRC_PATH}/toolchain/dump/udf_dump_task_host.cpp
    ${SRC_PATH}/toolchain/dump/udf_dump_task_device.cpp
    ${SRC_PATH}/toolchain/dump/udf_dump.cpp
    ${PROTO_SRCS}
)

set(LOCAL_STUB_FILES
    ../../../stub/slog_stub.cpp
    ../../../stub/mmpa_stub.cc
        ../../stub/drv_common_stub.cpp
    ../../stub/drv_buf_stub.cpp
    ../../stub/drv_queue_stub.cpp
)

set(BUILT_IN_LOCAL_STUB_FILES
    ../../../builtin_stub/hccl_test_stub.cpp
    ../../../builtin_stub/hal_stub.cpp
)

# built in flow func ut
set(LOCAL_BUILT_IN_FLOW_FUNC_SRC_FILES
    ${LOCAL_UDF_EXECUTOR_SRC_FILES}
)
file(GLOB_RECURSE LLM_FLOW_FUNC_SRC_FILES
    ${SRC_PATH}/built_in/*.cpp
)

set(LOCAL_BUILT_IN_FLOW_FUNC_TEST_CASE_FILES
    ../../main.cpp
    time_batch_flow_func_utest.cpp
    count_batch_flow_func_utest.cpp
    llm_service_flow_func_utest.cpp
)

add_executable(built_in_flow_func_ut
    ${LOCAL_STUB_FILES}
    ${BUILT_IN_LOCAL_STUB_FILES}
    ${LOCAL_BUILT_IN_FLOW_FUNC_SRC_FILES}
    ${LLM_FLOW_FUNC_SRC_FILES}
    ${LOCAL_BUILT_IN_FLOW_FUNC_TEST_CASE_FILES}
)

target_include_directories(built_in_flow_func_ut PRIVATE
    ${TOP_DIR}/inc
    ${TOP_DIR}/inc/driver
    ${TOP_DIR}/ace/comop/inc
    ${TOP_DIR}/ace/comop/inc/external
    ${TOP_DIR}/air/inc
    ${TOP_DIR}/air/dflow/inc
    ${TOP_DIR}/metadef/inc
    ${TOP_DIR}/metadef/inc/external
    ${SRC_PATH}/inc/external
    ${SRC_PATH}/inc/external/flow_func
    ${SRC_PATH}/
    ${CMAKE_BINARY_DIR}/proto/udf_exe/proto
    ../../../stub
    ../../../
    ${SRC_PATH}/built_in
)

target_link_libraries(built_in_flow_func_ut PRIVATE
    c_sec
    ascend_protobuf
    -rdynamic
    $<BUILD_INTERFACE:intf_llt_pub>
    $<BUILD_INTERFACE:slog_headers>
    $<BUILD_INTERFACE:mmpa_headers>
    -lrt
    -ldl
)
target_compile_options(built_in_flow_func_ut PRIVATE
    -rdynamic
    -fpermissive
    -fsanitize=undefined
    -static-libubsan
    -fno-sanitize=alignment
    -Werror
)

target_compile_definitions(built_in_flow_func_ut PRIVATE
    STATISTIC
    google=ascend_private
    UDF_TEST
)

run_llt_test(
    TARGET built_in_flow_func_ut
)
