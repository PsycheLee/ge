#------------------------- public ----------------------------
protobuf_generate(rts_engine_proto rts_engine_proto_c rts_engine_proto_h
                ${CMAKE_CURRENT_SOURCE_DIR}/proto/task.proto
                ${CMAKE_CURRENT_SOURCE_DIR}/proto/om.proto
                TARGET)

set(rts_engine_source
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/common/util.cpp
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/common/rt_log.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/common/error_code/error_code.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/engine/rts_engine.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/rts_ops_kernel_info.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/rts_ffts_plus_ops_kernel_info.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/op_factory.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/send_op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/recv_op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/stream_switch_op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/stream_active_op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/memcpy_async_op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/model_exit_op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/stream_merge_op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/end_graph_op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/stream_switchN_op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/memcpy_addr_async_op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/cmo_addr_op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/label_set_op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/label_switch_op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/recv_notify_op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/send_notify_op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/op_ffts_plus_factory.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/label_goto_op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/label_switch_by_index_op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/label_goto_ex_op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/npu_get_float_status_op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/npu_clear_float_status_op.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/npu_get_float_debug_status_op.cpp
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/npu_clear_float_debug_status_op.cpp
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/graph_optimizer/rts_graph_optimizer.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/graph_optimizer/rts_ffts_plus_graph_optimizer.cc
    ${rts_engine_proto_h}
)



set(rts_engine_include
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${METADEF_DIR}/inc
    ${METADEF_DIR}/inc/external
    ${METADEF_DIR}/inc/external/graph
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_BINARY_DIR}/proto/rts_engine_proto
    ${AIR_CODE_DIR}/inc
)

set(rts_kernel_builder_src
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/rts_ops_kernel_builder.cc
    ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/rts_ffts_plus_ops_kernel_builder.cc
)

#------------------------- rts_engine -------------------------
add_library(rts_engine SHARED
        ${rts_engine_source}
        ${rts_kernel_builder_src}
        ${AIR_CODE_DIR}/compiler/graphcompiler/engines/rts_engine/ops_kernel_store/op/op.cc
        )

add_dependencies(rts_engine rts_engine_proto)

target_include_directories(rts_engine PRIVATE
        ${rts_engine_include}
        ${CMAKE_BINARY_DIR}/proto/rts_engine_proto/
        )

target_compile_options(rts_engine PRIVATE
    -Wno-deprecated-declarations
    -std=c++11
    -fno-common
    -fno-strict-aliasing
    -Werror
    -Wextra
    -Wfloat-equal
)

target_compile_definitions(rts_engine PRIVATE
    google=ascend_private
)

target_link_options(rts_engine PRIVATE
    -rdynamic
    -Wl,-Bsymbolic
    -Wl,--exclude-libs,ALL
)

target_link_libraries(rts_engine PRIVATE
    intf_pub
    msprof_headers
    runtime_headers
    cce_headers
    air_headers
    -Wl,--no-as-needed
    slog
    error_manager
    graph
    register
    platform
    ascend_protobuf
    c_sec
    mmpa
    -Wl,--as-needed
    -lrt
    -ldl
    json
)

install(TARGETS rts_engine OPTIONAL
    EXPORT rts_engine-targets
    LIBRARY DESTINATION ${INSTALL_LIBRARY_DIR}
)

#------------------------- rts_engine_atc -------------------------
add_library(rts_engine_atc SHARED
            ${rts_kernel_builder_src}
            ${rts_engine_source}
            ${rts_engine_proto_h}
            )

add_dependencies(rts_engine_atc rts_engine_proto)

target_include_directories(rts_engine_atc PRIVATE
                    ${rts_engine_include}
                    ${CMAKE_BINARY_DIR}/proto/rts_engine_proto/
                    )

target_compile_definitions(rts_engine_atc PRIVATE
    LOG_CPP
    google=ascend_private
    )

target_compile_options(rts_engine_atc PRIVATE
        -fno-common
        -fno-strict-aliasing
        -Werror
        $<$<NOT:$<STREQUAL:${TARGET_SYSTEM_NAME},Windows>>:-Wextra>
        $<$<NOT:$<STREQUAL:${TARGET_SYSTEM_NAME},Windows>>:-Wno-error=unused-parameter>
        )

target_link_libraries(rts_engine_atc PRIVATE
    $<BUILD_INTERFACE:intf_pub>
    $<BUILD_INTERFACE:mmpa_headers>
    $<BUILD_INTERFACE:msprof_headers>
    $<BUILD_INTERFACE:slog_headers>
    $<BUILD_INTERFACE:tsch_headers>
    $<BUILD_INTERFACE:runtime_headers>
    $<BUILD_INTERFACE:cce_headers>
    $<BUILD_INTERFACE:atrace_headers>
    -Wl,--no-as-needed
    ascend_protobuf
    c_sec
    alog
    graph
    register
    runtime
    -Wl,--as-needed
)

set_target_properties(rts_engine_atc PROPERTIES
    OUTPUT_NAME rts_engine
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/atclib
)

install(TARGETS rts_engine_atc
          LIBRARY DESTINATION lib/atclib OPTIONAL
        )

############ librts_kernel_builder.a ############
add_library(rts_kernel_builder_host_static STATIC
        ${rts_kernel_builder_src}
        ${rts_engine_proto_h}
        )
add_dependencies(rts_kernel_builder_host_static rts_engine_proto)

target_include_directories(rts_kernel_builder_host_static PRIVATE
        ${rts_engine_include}
        ${CMAKE_BINARY_DIR}/proto/rts_engine_proto/
        )

target_compile_options(rts_kernel_builder_host_static PRIVATE
        -fno-common
        -fno-strict-aliasing
        -Werror
        $<$<NOT:$<STREQUAL:${TARGET_SYSTEM_NAME},Windows>>:-Wextra>
        $<$<NOT:$<STREQUAL:${TARGET_SYSTEM_NAME},Windows>>:-Wno-error=unused-parameter>
        )

target_link_libraries(rts_kernel_builder_host_static PRIVATE
        $<BUILD_INTERFACE:intf_pub>
        $<BUILD_INTERFACE:tsch_headers>
        $<BUILD_INTERFACE:runtime_headers> $<BUILD_INTERFACE:cce_headers> graph
        register
        ascend_protobuf
        c_sec
        alog
        )
target_compile_definitions(rts_kernel_builder_host_static PRIVATE
    LOG_CPP
    google=ascend_private
    )