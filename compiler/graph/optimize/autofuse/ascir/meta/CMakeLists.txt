add_library(ascir SHARED
        ascir_utils.cpp
        ascend_graph_code_dumper.cpp
)

target_include_directories(ascir PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(ascir PRIVATE
        google=ascend_private
)

target_link_libraries(ascir PUBLIC
        graph graph_base
        ascir_ops_headers
        c_sec
        slog
        mmpa
        aihac_ir
        ascend_protobuf
)

################################################################################
target_sources(aihac_codegen PRIVATE
    ascir_utils.cpp
    ascend_graph_code_dumper.cpp
)

target_include_directories(aihac_codegen PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
