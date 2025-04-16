file(GLOB_RECURSE CODEGEN_COMMON_SRCS CONFIGURE_DEPENDS "*.cpp" "*.cc")
add_library(ascgen_common SHARED
    ${CODEGEN_COMMON_SRCS}
)

if (ENABLE_OPEN_SRC)
    target_link_libraries(ascgen_common PUBLIC
        mmpa
        c_sec
        slog
        )
else ()
    target_link_libraries(ascgen_common PUBLIC
        $<BUILD_INTERFACE:intf_pub_cxx17>
        $<BUILD_INTERFACE:mmpa_headers>
        $<BUILD_INTERFACE:msprof_headers>
        $<BUILD_INTERFACE:slog_headers>
        mmpa
        c_sec
        slog
        json
        ascend_protobuf
    )
endif ()

################################################################################
target_sources(aihac_codegen PRIVATE
    ${CODEGEN_COMMON_SRCS}
)