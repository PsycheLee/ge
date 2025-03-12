file(GLOB_RECURSE SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
list(FILTER SOURCES EXCLUDE REGEX "autofuse_backend_stub.cpp")

add_library(test_optimize OBJECT
        ${SOURCES}
)
target_link_libraries(test_optimize PRIVATE
    optimize
    ascir
    optimize
    ascend_ir
    ascir_register
    ascgen_common
    asc_slog_stub
    graph
    e2e
    GTest::gtest)
