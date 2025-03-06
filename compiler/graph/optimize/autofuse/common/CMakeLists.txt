add_library(ascgen_log SHARED
    ascgen_log.cpp
)

if (ENABLE_OPEN_SRC)
    target_link_libraries(ascgen_log PUBLIC
        mmpa
        c_sec
        slog
        )
else ()
    target_link_libraries(ascgen_log PUBLIC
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
