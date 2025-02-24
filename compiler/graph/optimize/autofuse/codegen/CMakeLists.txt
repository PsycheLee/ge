add_library(codegen SHARED
    codegen_common.cpp
    codegen_proto.cpp
    codegen_kernel.cpp
    codegen_tiling.cpp
    codegen_tiling_data.cpp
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
target_link_libraries(codegen PUBLIC
    graph
    ascir
    ascgen_log
#    ${CODE_ROOT_DIR}/att/build/libatt.so
    nlohmann_json
    ascendc_api_extend
    )

