file(GLOB_RECURSE SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")

add_library(optimize SHARED
        ${SOURCES}
)

target_include_directories(optimize PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_options(optimize PRIVATE -fPIC -Wall -Wextra -Wpedantic -O2)

target_link_libraries(optimize PUBLIC
        ascir
        ascgen_log
        graph
        ascir
        slog
        graph_base
)
