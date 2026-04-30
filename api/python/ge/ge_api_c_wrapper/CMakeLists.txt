file(GLOB_RECURSE GE_API_C_WRAPPER CONFIGURE_DEPENDS "${AIR_CODE_DIR}/api/python/ge/ge_api_c_wrapper/*.cc")
list(REMOVE_ITEM GE_API_C_WRAPPER "${AIR_CODE_DIR}/api/python/ge/ge_api_c_wrapper/c_pyatc.cc")

add_library(graph_wrapper SHARED ${GE_API_C_WRAPPER})
target_compile_options(graph_wrapper PRIVATE ${AIR_COMMON_DYNAMIC_COMPILE_OPTION})
target_include_directories(graph_wrapper SYSTEM PRIVATE
    ${AIR_CODE_DIR}/base
)
target_link_libraries(graph_wrapper PRIVATE
        intf_pub
        slog_headers
        mmpa_headers
        metadef_headers
        c_sec
        graph
        graph_base
        -lrt
        -ldl
        ${AIR_COMMON_LINK_OPTION}
        air_headers
        runtime_headers
        msprof_headers
        ge_runner
        $<$<CONFIG:Release>:-s>
)

############ pyatc_wrapper ############
add_library(pyatc_wrapper SHARED
        "${AIR_CODE_DIR}/api/python/ge/ge_api_c_wrapper/c_pyatc.cc"
)
target_compile_options(pyatc_wrapper PRIVATE ${AIR_COMMON_DYNAMIC_COMPILE_OPTION})
target_include_directories(pyatc_wrapper SYSTEM PRIVATE
        ${AIR_CODE_DIR}/api/atc
)
target_link_options(pyatc_wrapper PRIVATE
        -Wl,-Bsymbolic
        -Wl,-rpath-link,${ASCEND_COMPILER_DIR}/stub
        -Wl,-rpath-link,${ASCEND_RUNTIME_DIR}/stub
)
target_link_libraries(pyatc_wrapper PRIVATE
        intf_pub
        atc_static
        -lrt
        -ldl
        ${AIR_COMMON_LINK_OPTION}
        $<$<CONFIG:Release>:-s>
)
