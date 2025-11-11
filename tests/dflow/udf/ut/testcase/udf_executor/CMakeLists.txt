set(BASE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(SRC_PATH
    ${TOP_DIR}/ace/hiva/fwk/udf
)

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
    ${SRC_PATH}/toolchain/profiling/udf_profiling_manager.cpp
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

set(LOCAL_UDF_EXECUTOR_TEST_CASE_FILES
    ../../main.cpp
    npu_sched_processor_utest.cpp
    flow_func_drv_manager_utest.cpp
    flow_func_manager_utest.cpp
    mbuf_flow_msg_utest.cpp
    flow_func_context_utest.cpp
    attr_value_impl_utest.cpp
    flow_func_model_utest.cpp
    flow_func_thread_pool_utest.cpp
    flow_func_executor_utest.cpp
    data_utils_utest.cpp
    main_utest.cpp
    flow_func_timer_utest.cpp
    ascend_string_utest.cpp
    flow_model_impl_utest.cpp
    flow_func_processor_utest.cpp
    flow_func_logger_utest.cpp
    flow_func_logger_flow_control_utest.cpp
    flow_func_profiling_utest.cpp
        flow_func_run_context_utest.cpp
    proxy_queue_wrapper_utest.cpp
    data_aligner_utest.cpp
    flow_func_dump_host_utest.cpp
    flow_func_dump_device_utest.cpp
    flow_func_statistic_utest.cpp
    memory_statistic_manager_utest.cpp
    mbuf_flow_msg_queue_utest.cpp
)

add_executable(flow_func_executor_ut
    ${LOCAL_UDF_EXECUTOR_SRC_FILES}
    ${LOCAL_STUB_FILES}
    ${LOCAL_UDF_EXECUTOR_TEST_CASE_FILES}
)

target_include_directories(flow_func_executor_ut PRIVATE
    ${TOP_DIR}/inc
    ${TOP_DIR}/inc/driver
    ${TOP_DIR}/air/inc
    ${TOP_DIR}/air/dflow/inc
    ${TOP_DIR}/metadef/inc
    ${TOP_DIR}/metadef/inc/external
    ${SRC_PATH}/inc/external
    ${SRC_PATH}/
    ${CMAKE_BINARY_DIR}/proto/udf_exe/proto
    ../../../stub
    ../../../
)

target_link_libraries(flow_func_executor_ut PRIVATE
    c_sec
    ascend_protobuf
    -rdynamic
    $<BUILD_INTERFACE:intf_llt_pub>
    $<BUILD_INTERFACE:slog_headers>
    $<BUILD_INTERFACE:mmpa_headers>
    -lrt
    -ldl
)
target_compile_options(flow_func_executor_ut PRIVATE
    -rdynamic
    -fpermissive
    -fsanitize=undefined
    -static-libubsan
    -fno-sanitize=alignment
    -Werror
)

target_compile_definitions(flow_func_executor_ut PRIVATE
    STATISTIC
    google=ascend_private
    UDF_TEST
)

run_llt_test(
    TARGET flow_func_executor_ut
)
