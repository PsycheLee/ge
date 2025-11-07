add_subdirectory(pne/cpu)
add_subdirectory(pne/udf)

set(RUNNER_SRC_LIST
    "session/dflow_api.cc"
    "session/dflow_session_impl.cc"
    "session/dflow_session_manager.cc"
)

if (NOT ENABLE_D AND NOT ENABLE_ACL AND NOT ENABLE_MS_TESTCASES)
message("CMAKE_CXX_COMPILER_VERSION = ${CMAKE_CXX_COMPILER_VERSION}")
add_library(dflow_runner SHARED
    ${RUNNER_SRC_LIST}
)

target_compile_definitions(dflow_runner PRIVATE
    PROTOBUF_INLINE_NOT_IN_HEADERS=0
    REUSE_MEMORY=1
    google=ascend_private
    $<$<STREQUAL:${ENABLE_OPEN_SRC},True>:ONLY_COMPILE_OPEN_SRC>
)

target_compile_options(dflow_runner PRIVATE
    -O2
    -fno-common
    -Werror
    -Wextra
    -Wfloat-equal
    -fvisibility=default
)

target_include_directories(dflow_runner SYSTEM PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${AIR_CODE_DIR}/base
    ${AIR_CODE_DIR}/compiler
    ${AIR_CODE_DIR}/runtime/v1
    ${AIR_CODE_DIR}/inc
    ${AIR_CODE_DIR}/runner
    ${AIR_CODE_DIR}
    ${CMAKE_BINARY_DIR}
    ${CMAKE_BINARY_DIR}/proto/data_flow_protos
    ${CMAKE_BINARY_DIR}/proto/graphengine_protos
    ${METADEF_DIR}/pkg_inc
    )

target_link_options(dflow_runner PRIVATE
    -Wl,-Bsymbolic
)

target_link_libraries(dflow_runner
    PRIVATE
        intf_pub
        ge_compiler
        -Wl,--as-needed
        graph
        graph_base
        ge_common
        ge_common_base
        runtime
        error_manager
        $<$<BOOL:${ENABLE_OPEN_SRC}>:adcore>
        slog
        c_sec
        ascend_protobuf
        profapi_share
        static_mmpa
        -Wl,--no-as-needed
        -lrt
        -ldl
    PUBLIC
        air_headers
)
endif()