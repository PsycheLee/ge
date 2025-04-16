file(GLOB_RECURSE SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")

add_library(optimize SHARED
        ${SOURCES}
)

target_include_directories(optimize PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_options(optimize PRIVATE -fPIC -Werror -fno-common -Wextra -Wfloat-equal -O2)

if (ENABLE_OPEN_SRC)
    target_link_libraries(optimize PUBLIC
            ascir
            ascgen_common
            graph
            ascir
            slog
            graph_base
            ascir_builtin_ops
    )
else ()
    target_link_libraries(optimize PUBLIC
            graph
            slog
            graph_base
            c_sec
    )
endif ()

################################################################################
target_sources(aihac_codegen PRIVATE
    ${SOURCES}
)

target_include_directories(aihac_codegen PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
