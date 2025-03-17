Python3_add_library(pyautofuse MODULE
        pyascir.cpp pyascir_types.cpp
        pyautofuse.cpp
)

target_compile_options(pyautofuse PRIVATE -pedantic)

target_include_directories(pyautofuse PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../
        ${CMAKE_CURRENT_SOURCE_DIR}/../../optimize
        ${CMAKE_CURRENT_SOURCE_DIR}/../../codegen
)

target_compile_definitions(pyautofuse PRIVATE
        google=ascend_private
)

if (ENABLE_OPEN_SRC)
    target_link_libraries(pyautofuse PUBLIC
        aihac_codegen
        ascend_ir
        ascend_protobuf
        graph
        graph_base
        )
else ()
    target_link_libraries(pyautofuse PRIVATE
        aihac_codegen
        ascend_ir
        ascend_protobuf
        graph
        graph_base
        slog
        $<BUILD_INTERFACE:ascir_ops_headers>
        $<BUILD_INTERFACE:c_sec_headers>
        $<BUILD_INTERFACE:slog_headers>
        )
endif ()
