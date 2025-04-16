add_library(codegen SHARED
    codegen_proto.cpp
    codegen_kernel.cpp
    codegen_tiling.cpp
    codegen_tiling_data.cpp
    codegen_infershape.cpp
    codegen.cpp
    tiling_key_stub.cpp
    )

set(CMAKE_LIBRARY_PATH "${CMAKE_LIBRARY_PATH};${CODE_ROOT_DIR}/att/build")

message("metadef dir: " ${METADEF_DIR})
target_include_directories(codegen PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CODE_ROOT_DIR}/common
    ${CODE_ROOT_DIR}/att
    )

if (ENABLE_OPEN_SRC)
    target_link_libraries(codegen PUBLIC
        graph
        ascir
        ascgen_common
        aihac_symbolizer
        att
        json
        ascendc_api_extend
    )
else ()
    target_link_libraries(codegen PUBLIC
        $<BUILD_INTERFACE:mmpa_headers>
        $<BUILD_INTERFACE:msprof_headers>
        $<BUILD_INTERFACE:slog_headers>
        mmpa
        c_sec
        slog
        ascend_protobuf
        graph
        json
        ascendc_api_extend
    )
endif ()

################################################################################
target_sources(aihac_codegen PRIVATE
    codegen_proto.cpp
    codegen_kernel.cpp
    codegen_tiling.cpp
    codegen_tiling_data.cpp
    codegen_infershape.cpp
    codegen.cpp
    tiling_key_stub.cpp
)

target_include_directories(aihac_codegen PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CODE_ROOT_DIR}/common
    ${CODE_ROOT_DIR}/att
)