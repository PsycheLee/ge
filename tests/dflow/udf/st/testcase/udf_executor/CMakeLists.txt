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

set(LOCAL_SRC_FILES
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
    ${SRC_PATH}/toolchain/dump/udf_dump.cpp
    ${SRC_PATH}/toolchain/dump/udf_dump_task_host.cpp
    ${SRC_PATH}/toolchain/dump/udf_dump_task_device.cpp
    ${PROTO_SRCS}
)

set(LOCAL_TEST_CASE_FILES
    ../../main.cpp
    main_stest.cpp
    flow_func_model_stest.cpp
    attr_value_impl_stest.cpp
    flow_func_thread_pool_stest.cpp
    flow_func_manager_stest.cpp
    flow_func_drv_manager_stest.cpp
    flow_func_executor_stest.cpp
    flow_func_executor_with_proxy_stest.cpp
    flow_func_executor_with_npu_sched_model.cpp
    muti_in_out_stest.cpp
    empty_input_stest.cpp
    balance_align_stest.cpp
    run_flow_model_stest.cpp
    run_flow_model_with_proxy_stest.cpp
    ascend_string_stest.cpp
    multi_flow_func_stest.cpp
    flow_func_logger_stest.cpp
    flow_func_profiling_stest.cpp
    flow_func_dump_host_stest.cpp
    flow_func_dump_device_stest.cpp
        memory_statistic_manager_stest.cpp
)

add_executable(flow_func_executor_st
    ${LOCAL_SRC_FILES}
    ${LOCAL_STUB_FILES}
    ${LOCAL_TEST_CASE_FILES}
)

target_include_directories(flow_func_executor_st PRIVATE
    ../../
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
    ../../..
)

target_link_libraries(flow_func_executor_st PRIVATE
    c_sec
    ascend_protobuf
    -rdynamic
    $<BUILD_INTERFACE:intf_llt_pub>
    $<BUILD_INTERFACE:slog_headers>
    $<BUILD_INTERFACE:mmpa_headers>
    -lrt
    -ldl
)
target_compile_options(flow_func_executor_st PRIVATE
    -rdynamic
    -fpermissive
    -fsanitize=undefined
    -static-libubsan
    -fno-sanitize=alignment
    -Werror
)

target_compile_definitions(flow_func_executor_st PRIVATE
    STATISTIC
    google=ascend_private
    UDF_TEST
)

run_llt_test(
    TARGET flow_func_executor_st
)
