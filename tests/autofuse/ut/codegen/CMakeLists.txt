
file(GLOB_RECURSE CODEGEN_TEST_SRCS CONFIGURE_DEPENDS "*.cpp")
add_library(test_codegen OBJECT
        ${CODEGEN_TEST_SRCS}
)
target_link_libraries(test_codegen
    codegen
    aihac_ir
    graph_base
    graph
    ascir
    ascgen_common
    aihac_symbolizer
    json
    ascendc_api_extend
    GTest::gtest)
