add_library(ascgen_log SHARED
    ascgen_log.cpp
)

target_link_libraries(ascgen_log PUBLIC
    mmpa
    c_sec
    slog
)