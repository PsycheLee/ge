add_subdirectory(api_call)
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