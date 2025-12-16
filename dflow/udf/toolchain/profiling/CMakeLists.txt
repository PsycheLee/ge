###for profiling so, This so cannot be deleted for compatibility purposes
set(udf_profiling_files
    udf_profiling_manager.cpp)
##for so inc path
set(profiling_inc_path
    ${CMAKE_CURRENT_SOURCE_DIR}/
    ${CMAKE_CURRENT_SOURCE_DIR}/../../
    ${CMAKE_CURRENT_SOURCE_DIR}/../../inc/external
)

add_library(udf_profiling SHARED
    ${udf_profiling_files}
)
target_include_directories(udf_profiling PRIVATE
    ${profiling_inc_path}
)

target_compile_options(udf_profiling PRIVATE
    -ftrapv
    -O2
    -fvisibility-inlines-hidden
    -fvisibility=hidden
    -Werror
    -Wextra
    -Wfloat-equal
    -fno-common
)

target_link_libraries(udf_profiling PRIVATE
    $<BUILD_INTERFACE:intf_pub>
    $<BUILD_INTERFACE:slog_headers>
    $<IF:$<STREQUAL:${PRODUCT_SIDE},device>,alog,unified_dlog>
)

set(INSTALL_LIBRARY_DIR lib)

install(TARGETS udf_profiling OPTIONAL
    EXPORT udf_profiling-targets
    LIBRARY DESTINATION ${INSTALL_LIBRARY_DIR}
    RUNTIME DESTINATION ${INSTALL_LIBRARY_DIR}
)
