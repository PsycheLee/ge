add_library(ascir SHARED
        ascir_utils.cpp
)

target_include_directories(ascir PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(ascir PUBLIC
        graph graph_base
        ascir_ops_headers
        mmpa
        ascend_ir
)
